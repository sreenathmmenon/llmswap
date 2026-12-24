"""
Memory-based caching for LLM responses with TTL and size limits.
"""

import copy
import hashlib
import json
import math
import sys
import threading
import time
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Optional


class InMemoryCache:
    """Memory-based cache for LLM responses with TTL and size limits"""

    def __init__(self, max_memory_mb: int = 100, default_ttl: int = 3600):
        """
        Initialize the in-memory cache.

        Args:
            max_memory_mb: Maximum memory usage in megabytes
            default_ttl: Default time-to-live in seconds
        """
        if (
            isinstance(max_memory_mb, bool)
            or not isinstance(max_memory_mb, (int, float))
            or not math.isfinite(float(max_memory_mb))
            or not 0 < max_memory_mb <= 10_240
        ):
            raise ValueError("max_memory_mb must be finite and between 0 and 10240")
        if (
            isinstance(default_ttl, bool)
            or not isinstance(default_ttl, (int, float))
            or not math.isfinite(float(default_ttl))
            or not 0 < default_ttl <= 31_536_000
        ):
            raise ValueError("default_ttl must be finite and at most one year")

        # Response storage with hash keys
        self._responses: Dict[str, Dict[str, Any]] = {}
        # Expiry timestamps for cached entries
        self._expiry_map: Dict[str, float] = {}
        # Access count for statistics
        self._access_count: Dict[str, int] = {}
        # Exact deep-size measurement captured when each isolated value is stored.
        self._entry_sizes: Dict[str, int] = {}
        # Memory limit in bytes
        self._memory_limit = max_memory_mb * 1024 * 1024
        # Current memory usage
        self._current_size = 0
        # Default TTL
        self._default_ttl = default_ttl
        # Thread safety
        self._lock = threading.Lock()
        # Cache statistics
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve a cached response if it exists and hasn't expired.

        Args:
            key: Cache key

        Returns:
            Cached response data or None if not found/expired
        """
        with self._lock:
            if key not in self._responses:
                self._misses += 1
                return None

            # Check expiry
            if time.monotonic() > self._expiry_map[key]:
                # Entry has expired
                self._remove_entry(key)
                self._misses += 1
                return None

            # Never expose the cache's owned object graph to callers. Responses
            # contain nested usage/metadata mappings that callers commonly mutate.
            try:
                isolated_result = copy.deepcopy(self._responses[key])
            except Exception:
                self._remove_entry(key)
                self._misses += 1
                return None
            self._hits += 1
            self._access_count[key] = self._access_count.get(key, 0) + 1
            return isolated_result

    def set(self, key: str, value: Dict[str, Any], ttl: Optional[int] = None) -> bool:
        """
        Store a response in cache with TTL.

        Args:
            key: Cache key
            value: Response data to cache
            ttl: Time-to-live in seconds (uses default if not specified)

        Returns:
            True if stored successfully, False if size limit exceeded
        """
        ttl = ttl if ttl is not None else self._default_ttl
        if (
            isinstance(ttl, bool)
            or not isinstance(ttl, (int, float))
            or not math.isfinite(float(ttl))
            or not 0 < ttl <= 31_536_000
        ):
            raise ValueError("ttl must be finite, positive, and at most one year")
        if not isinstance(key, str) or not key:
            raise ValueError("key must be a non-empty string")
        if not isinstance(value, Mapping):
            raise TypeError("value must be a mapping")

        # Own a completely separate object graph. If a provider SDK object cannot
        # be copied safely, skip caching rather than retaining a mutable alias.
        if self._deep_size(key) + self._deep_size(value) > self._memory_limit:
            return False
        try:
            isolated_value = copy.deepcopy(value)
        except Exception:
            return False
        entry_size = self._deep_size(key) + self._deep_size(isolated_value)

        with self._lock:
            # A replacement gets credit for the entry it supersedes.
            existing_size = self._entry_sizes.get(key, 0)
            projected_size = self._current_size - existing_size + entry_size
            if projected_size > self._memory_limit:
                self._evict_until_fits(entry_size, existing_size, exclude={key})

                # Check again after eviction
                existing_size = self._entry_sizes.get(key, 0)
                if self._current_size - existing_size + entry_size > self._memory_limit:
                    return False

            # Remove old entry if it exists
            if key in self._responses:
                self._remove_entry(key)

            # Store new entry
            self._responses[key] = isolated_value
            self._expiry_map[key] = time.monotonic() + ttl
            self._access_count[key] = 0
            self._entry_sizes[key] = entry_size
            self._current_size += entry_size

            return True

    def invalidate(self, key: str) -> bool:
        """
        Remove a specific entry from cache.

        Args:
            key: Cache key to invalidate

        Returns:
            True if entry was removed, False if not found
        """
        with self._lock:
            if key in self._responses:
                self._remove_entry(key)
                return True
            return False

    def clear(self) -> None:
        """Clear all cached entries."""
        with self._lock:
            self._responses.clear()
            self._expiry_map.clear()
            self._access_count.clear()
            self._entry_sizes.clear()
            self._current_size = 0
            self._hits = 0
            self._misses = 0

    def get_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.

        Returns:
            Dictionary with cache statistics
        """
        with self._lock:
            total_requests = self._hits + self._misses
            hit_rate = (self._hits / total_requests * 100) if total_requests > 0 else 0

            return {
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(hit_rate, 2),
                "entries": len(self._responses),
                "memory_used_mb": round(self._current_size / (1024 * 1024), 2),
                "memory_limit_mb": self._memory_limit / (1024 * 1024),
            }

    def _remove_entry(self, key: str) -> None:
        """Remove an entry from cache (internal use only)."""
        if key in self._responses:
            entry_size = self._entry_sizes.pop(key, 0)
            del self._responses[key]
            del self._expiry_map[key]
            if key in self._access_count:
                del self._access_count[key]
            self._current_size -= entry_size

    def _evict_until_fits(self, entry_size, existing_size=0, exclude=None) -> None:
        """Evict the least-used entries until one admission fits or none remain."""

        excluded = set(exclude or ())
        candidates = sorted(
            (key for key in self._access_count if key not in excluded),
            key=lambda key: (self._access_count[key], key),
        )
        for candidate in candidates:
            if self._current_size - existing_size + entry_size <= self._memory_limit:
                break
            self._remove_entry(candidate)

    @classmethod
    def _deep_size(cls, value: Any, seen=None) -> int:
        """Measure Python object graph iteratively without recursion DoS or cycle loops."""
        visited = set() if seen is None else seen
        total = 0
        stack = [value]
        while stack:
            current = stack.pop()
            identity = id(current)
            if identity in visited:
                continue
            visited.add(identity)
            total += sys.getsizeof(current)
            if isinstance(current, Mapping):
                for key, item in current.items():
                    stack.append(key)
                    stack.append(item)
            elif isinstance(current, (list, tuple, set, frozenset)):
                stack.extend(current)
            elif hasattr(current, "__dict__"):
                stack.append(vars(current))
        return total

    @staticmethod
    def _canonical_key_value(value: Any, seen=None) -> Any:
        """Convert broad context values to deterministic, JSON-safe identities."""

        if seen is None:
            seen = set()
        if value is None or isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                return {"__float__": repr(value)}
            return value
        if isinstance(value, (datetime, date)):
            return {"__datetime__": value.isoformat()}
        if isinstance(value, Path):
            return {"__path__": str(value)}

        identity = id(value)
        if identity in seen:
            return {"__cycle__": identity}
        seen.add(identity)
        try:
            if isinstance(value, Mapping):
                entries = [
                    [
                        InMemoryCache._canonical_key_value(key, seen),
                        InMemoryCache._canonical_key_value(item, seen),
                    ]
                    for key, item in value.items()
                ]
                entries.sort(
                    key=lambda item: json.dumps(
                        item[0], sort_keys=True, separators=(",", ":")
                    )
                )
                return {"__mapping__": entries}
            if isinstance(value, (list, tuple)):
                return [
                    InMemoryCache._canonical_key_value(item, seen) for item in value
                ]
            if isinstance(value, (set, frozenset)):
                items = [
                    InMemoryCache._canonical_key_value(item, seen) for item in value
                ]
                return {
                    "__set__": sorted(
                        items,
                        key=lambda item: json.dumps(
                            item, sort_keys=True, separators=(",", ":")
                        ),
                    )
                }
            # Unsupported objects are isolated by runtime identity. This makes
            # them deliberate cache misses across instances without calling a
            # potentially unsafe or unstable custom repr().
            return {
                "__object__": f"{type(value).__module__}.{type(value).__qualname__}",
                "identity": identity,
            }
        finally:
            seen.discard(identity)

    @staticmethod
    def create_cache_key(
        prompt: str,
        context: Optional[Dict[str, Any]] = None,
        *,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        request_kind: str = "query",
        tools: Optional[Any] = None,
        options: Optional[Dict[str, Any]] = None,
        policy_mode: Optional[str] = None,
        deployment: Optional[str] = None,
    ) -> str:
        """Create a cache key from prompt, policy, deployment, and optional context."""
        key_data = {
            "prompt": prompt,
            "context": context,
            "provider": provider,
            "model": model,
            "request_kind": request_kind,
            "tools": tools,
            "options": options,
            "policy_mode": policy_mode,
            "deployment": deployment,
        }
        serialized = json.dumps(
            InMemoryCache._canonical_key_value(key_data),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

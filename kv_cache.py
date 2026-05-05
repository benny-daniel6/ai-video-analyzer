# real-time-vqa/kv_cache.py

import collections
import threading
from typing import Any, Dict, List, Optional
import numpy as np

# A simple thread-safe, in-memory Key-Value cache using a deque
# to store the most recent N items. This is the lynchpin of our
# decoupled architecture, allowing the high-frequency Perception Service
# to store data that the on-demand Reasoning Service can query.

class KVCache:
    """
    A thread-safe, in-memory cache to store the last N frames of visual context.
    
    Attributes:
        capacity (int): The maximum number of items to store in the cache.
        cache (collections.deque): A deque to store the cached items.
        lock (threading.Lock): A lock to ensure thread-safe access to the cache.
    """
    def __init__(self, capacity: int = 300):
        """
        Initializes the KV Cache.
        
        Args:
            capacity (int): The maximum number of frames/detection results to store.
                            Default is 300, equivalent to 10 seconds at 30 FPS.
        """
        self.capacity = capacity
        self.cache = collections.deque(maxlen=self.capacity)
        self.lock = threading.Lock()

    def put(self, key: Any, value: Dict[str, Any]):
        """
        Adds a new key-value pair to the cache, evicting the oldest if capacity is reached.
        
        Args:
            key: A unique identifier for the cache entry (e.g., timestamp, frame count).
            value: The data to store. Expected to be a dictionary containing at least
                   'detections' and optionally 'annotated_frame'.
        """
        with self.lock:
            self.cache.append((key, value))

    def get_latest(self) -> Optional[Dict[str, Any]]:
        """
        Retrieves the most recently added item from the cache.
        
        Returns:
            The most recent value dictionary, or None if the cache is empty.
        """
        with self.lock:
            if not self.cache:
                return None
            # The last item in the deque is the most recent
            return self.cache[-1][1]

    def get_temporal_window(self, num_frames: int) -> List[Dict[str, Any]]:
        """
        Retrieves the last `num_frames` of data from the cache.
        
        Args:
            num_frames (int): The number of recent frames to retrieve.
            
        Returns:
            A list of value dictionaries for the requested frames.
        """
        with self.lock:
            if not self.cache:
                return []
            
            # Get the last num_frames items from the deque
            num_to_get = min(num_frames, len(self.cache))
            return [item[1] for item in list(self.cache)[-num_to_get:]]
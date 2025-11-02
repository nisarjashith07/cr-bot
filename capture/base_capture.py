"""
Base class for screen capture implementations
"""

from abc import ABC, abstractmethod
import numpy as np
import time
from collections import deque


class BaseCapture(ABC):
    """Abstract base class for screen capture"""
    
    def __init__(self, target_fps=30):
        self.target_fps = target_fps
        self.frame_time = 1.0 / target_fps
        self.fps_buffer = deque(maxlen=30)
        self.frame_count = 0
        self.last_time = time.time()
        
    @abstractmethod
    def capture_frame(self) -> np.ndarray:
        """
        Capture a single frame
        Returns: numpy array of shape (H, W, 3) in BGR format
        """
        pass
    
    @abstractmethod
    def start(self):
        """Initialize capture system"""
        pass
    
    @abstractmethod
    def stop(self):
        """Cleanup capture system"""
        pass
    
    def get_fps(self) -> float:
        """Calculate current FPS"""
        current_time = time.time()
        elapsed = current_time - self.last_time
        
        if elapsed > 0:
            fps = 1.0 / elapsed
            self.fps_buffer.append(fps)
        
        self.last_time = current_time
        self.frame_count += 1
        
        return np.mean(self.fps_buffer) if len(self.fps_buffer) > 0 else 0.0
    
    def wait_for_next_frame(self):
        """Sleep to maintain target FPS"""
        elapsed = time.time() - self.last_time
        sleep_time = self.frame_time - elapsed
        
        if sleep_time > 0:
            time.sleep(sleep_time)
"""
Rate limiter for Gemini API calls to handle quota limits.

This module provides rate limiting functionality to prevent hitting
the Gemini API quota limits during training.
"""

import time
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class RateLimiter:
    """
    Rate limiter to control API call frequency.
    
    Implements a simple token bucket algorithm to ensure we don't
    exceed the API quota limits.
    
    Attributes:
        max_requests: Maximum requests per time window.
        time_window: Time window in seconds.
        requests: List of request timestamps.
    """
    
    def __init__(
        self,
        max_requests: int = 8,  # Conservative limit (10 per minute)
        time_window: int = 60   # 60 seconds
    ):
        """
        Initialize the rate limiter.
        
        Args:
            max_requests: Maximum requests per time window.
            time_window: Time window in seconds.
        """
        self.max_requests = max_requests
        self.time_window = time_window
        self.requests = []
    
    def wait_if_needed(self) -> float:
        """
        Wait if necessary to respect rate limits.
        
        Returns:
            Time waited in seconds.
        """
        current_time = time.time()
        
        # Remove old requests outside the time window
        self.requests = [
            req_time for req_time in self.requests
            if current_time - req_time < self.time_window
        ]
        
        # If we're at the limit, wait until the oldest request expires
        if len(self.requests) >= self.max_requests:
            oldest_request = min(self.requests)
            wait_time = self.time_window - (current_time - oldest_request) + 1
            if wait_time > 0:
                logger.info("Rate limit reached, waiting %.1f seconds", wait_time)
                time.sleep(wait_time)
                return wait_time
        
        # Record this request
        self.requests.append(current_time)
        return 0.0


class RetryHandler:
    """
    Handles retries for API calls with exponential backoff.
    
    Provides retry logic for handling temporary API failures
    and rate limit errors.
    """
    
    def __init__(
        self,
        max_retries: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 60.0
    ):
        """
        Initialize the retry handler.
        
        Args:
            max_retries: Maximum number of retries.
            base_delay: Base delay in seconds for exponential backoff.
            max_delay: Maximum delay in seconds.
        """
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
    
    def should_retry(self, error: Exception) -> bool:
        """
        Determine if an error should trigger a retry.
        
        Args:
            error: The exception that occurred.
            
        Returns:
            True if the error should trigger a retry.
        """
        error_str = str(error).lower()
        return any(keyword in error_str for keyword in [
            '429', '503', 'rate', 'quota', 'exhausted', 'too many requests', 
            'service unavailable', 'overloaded', 'try again later'
        ])
    
    def get_retry_delay(self, attempt: int) -> float:
        """
        Calculate delay for exponential backoff.
        
        Args:
            attempt: Current attempt number (0-based).
            
        Returns:
            Delay in seconds.
        """
        delay = self.base_delay * (2 ** attempt)
        return min(delay, self.max_delay)
    
    def execute_with_retry(
        self,
        func,
        *args,
        **kwargs
    ) -> Optional[any]:
        """
        Execute a function with retry logic.
        
        Args:
            func: Function to execute.
            *args: Positional arguments for the function.
            **kwargs: Keyword arguments for the function.
            
        Returns:
            Function result or None if all retries failed.
        """
        last_error = None
        
        for attempt in range(self.max_retries + 1):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_error = e
                
                if attempt == self.max_retries:
                    logger.error(
                        "All retries failed for %s: %s",
                        func.__name__,
                        e
                    )
                    return None
                
                if not self.should_retry(e):
                    logger.error(
                        "Non-retryable error in %s: %s",
                        func.__name__,
                        e
                    )
                    return None
                
                delay = self.get_retry_delay(attempt)
                logger.warning(
                    "Retry %d/%d for %s after %.1f seconds: %s",
                    attempt + 1,
                    self.max_retries,
                    func.__name__,
                    delay,
                    e
                )
                time.sleep(delay)
        
        return None


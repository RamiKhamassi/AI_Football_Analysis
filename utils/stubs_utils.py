import os
import pickle

def read_stub(enabled, path):
    """
    Read cached data from a pickle file if it exists.
    
    Args:
        enabled (bool): Whether reading from stub is enabled.
        path (str): Path to the pickle file.
        
    Returns:
        Cached data if available, None otherwise.
    """
    if not enabled:
        return None
        
    if not os.path.exists(path):
        print(f"Stub file not found: {path}")
        return None
        
    try:
        with open(path, 'rb') as f:
            data = pickle.load(f)
        print(f"Successfully read from stub: {path}")
        return data
    except Exception as e:
        print(f"Error reading stub {path}: {e}")
        return None
        
def save_stub(path, data):
    """
    Save data to a pickle file for caching.
    
    Args:
        path (str): Path where to save the pickle file.
        data: Data to save.
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    try:
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        print(f"Successfully saved stub to {path}")
    except Exception as e:
        print(f"Error saving stub to {path}: {e}")
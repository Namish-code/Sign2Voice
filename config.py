"""
Configuration constants for the Sign2Voice backend server.
Shared across MediaPipe processing, inference, and state machine logic.
"""
import os
import numpy as np

# --- Server ---
HOST = "127.0.0.1"
PORT = 5000
DEBUG = False

# --- Video / Temporal Windowing ---
TARGET_FPS = 30
SEQUENCE_LENGTH = 30          # ~1 second per gesture window
MODEL_MAX_FRAMES = 80         # model's padded input dimension
NUM_POSE_LANDMARKS = 5        # indices: [0, 11, 12, 13, 14] -> 15 coordinates
NUM_HAND_LANDMARKS = 21       # 21 per hand * 3 coordinates = 63 coordinates each
NUM_FEATURES = 141            # 15 (pose) + 63 (lh) + 63 (rh) = 141 features

# --- MediaPipe Confidence / Speed ---
MIN_DETECTION_CONFIDENCE = 0.3
MIN_TRACKING_CONFIDENCE = 0.3

# --- Debounce / State Machine ---
CONFIDENCE_THRESHOLD = 0.50   # minimum confidence to commit a gesture
MIN_CONSECUTIVE_FRAMES = 3    # frames required before committing a sign (~0.1s)
NEUTRAL_LABEL = "NEUTRAL"
PAUSE_DURATION_SEC = 0.8      # pause duration before allowing repetition

# --- CLAHE (Low-light handling) ---
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)

# --- Model & Labels ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "sign_language_model.keras")

ACTIONS = np.array([
    'actor', 'adult', 'afternoon', 'alive', 'alright', 'animal', 'artist', 'attack', 'author', 'baby',
    'bad', 'bag', 'ball', 'bank', 'bathroom', 'beautiful', 'bed', 'bedroom', 'bicycle', 'biglarge',
    'bill', 'bird', 'black', 'blind', 'blue', 'boat', 'book', 'box', 'boy', 'brother',
    'brown', 'bus', 'camera', 'car', 'card', 'cat', 'cellphone', 'chair', 'cheap', 'child',
    'city', 'clean', 'clock', 'clothing', 'cold', 'colour', 'computer', 'cool', 'court', 'cow',
    'crowd', 'curved', 'daughter', 'dead', 'deaf', 'death', 'deep', 'dirty', 'doctor', 'dog',
    'door', 'dream', 'dress', 'dry', 'election', 'energy', 'evening', 'exercise', 'exmonsoon', 'expensive',
    'fall', 'family', 'famous', 'fan', 'fast', 'father', 'female', 'fish', 'flat', 'friday',
    'friend', 'gift', 'girl', 'god', 'good', 'goodafternoon', 'goodevening', 'goodmorning', 'goodnight', 'grandfather',
    'grandmother', 'green', 'grey', 'ground', 'gun', 'happy', 'hard', 'hat', 'he', 'healthy',
    'heavy', 'hello', 'high', 'horse', 'hospital', 'hot', 'hour', 'house', 'howareyou', 'husband',
    'i', 'india', 'it', 'job', 'key', 'king', 'kitchen', 'lamp', 'laptop', 'lawyer',
    'letter', 'library', 'light', 'location', 'lock', 'long', 'loose', 'loud', 'low', 'male',
    'man', 'manager', 'market', 'marriage', 'mean', 'medicine', 'minute', 'monday', 'money', 'month',
    'morning', 'mother', 'mouse', 'narrow', 'neighbour', 'new', 'newspaper', 'nice', 'night', 'office',
    'old', 'orange', 'page', 'paint', 'pant', 'paper', 'parent', 'park', 'patient', 'peace',
    'pen', 'pencil', 'photograph', 'pink', 'plane', 'player', 'pleased', 'pocket', 'police', 'poor',
    'president', 'price', 'priest', 'queen', 'quiet', 'raceethnicity', 'radio', 'red', 'religion', 'reporter',
    'restaurant', 'rich', 'ring', 'sad', 'saturday', 'school', 'science', 'screen', 'season', 'second',
    'secretary', 'shallow', 'she', 'shirt', 'shoes', 'short', 'sick', 'sign', 'sister', 'skirt',
    'slow', 'smalllittle', 'soap', 'soft', 'soldier', 'son', 'sport', 'spring', 'storeorshop', 'streetorroad',
    'strong', 'student', 'suit', 'summer', 'sunday', 'table', 'tall', 'teacher', 'team', 'technology',
    'telephone', 'television', 'temple', 'thankyou', 'they', 'thick', 'thin', 'thursday', 'tight', 'time',
    'today', 'tomorrow', 'tool', 'train', 'trainstation', 'trainticket', 'transportation', 'truck', 'tshirt', 'tuesday',
    'ugly', 'university', 'waiter', 'war', 'warm', 'we', 'weak', 'wednesday', 'week', 'wet',
    'white', 'wide', 'wife', 'window', 'winter', 'woman', 'year', 'yellow', 'yesterday', 'you',
    'young', 'youplural'
])

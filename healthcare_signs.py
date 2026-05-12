# Healthcare Sign Language Mappings
# Maps ISL gesture labels (A-Z, 1-9) to healthcare terms
# The model was trained on A-Z + digits, so we map specific letters/numbers
# to healthcare-relevant words. You can reassign these based on which
# gestures you actually collect data for.

# FORMAT: 'MODEL_LABEL': ('English Term', 'Hindi Term', 'emoji')
HEALTHCARE_SIGNS = {
    'H': ('Help',       'मदद करो',      '🆘'),
    'W': ('Water',      'पानी',          '💧'),
    'P': ('Pain',       'दर्द',           '😣'),
    'D': ('Doctor',     'डॉक्टर',        '👨‍⚕️'),
    'M': ('Medicine',   'दवाई',          '💊'),
    'F': ('Fever',      'बुखार',         '🌡️'),
    'A': ('Headache',   'सिरदर्द',       '🤕'),
    'Z': ('Dizziness',  'चक्कर',         '😵'),
    'B': ('Bathroom',   'शौचालय',        '🚻'),
    'E': ('Emergency',  'आपातकाल',      '🚨'),
    'Y': ('Yes',        'हाँ',            '✅'),
    'N': ('No',         'नहीं',           '❌'),
    'G': ('Family',     'परिवार',        '👨‍👩‍👧'),
    'O': ('Food',       'खाना',          '🍽️'),
    'S': ('Stop/Wait',  'रुको',          '✋'),
}

# Signs not mapped to healthcare — shown as raw ISL letter/number
# (all others in A-Z + 1-9 fall through as plain ISL output)

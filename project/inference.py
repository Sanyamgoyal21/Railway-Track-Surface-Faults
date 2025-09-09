# Test Single Image Locally
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

# Load Model
model = load_model('rail_defect_detector.h5')

class_labels = ['grooves', 'joints', 'cracks', 'flakings', 'shellings', 'spallings', 'squats']

def predict_defect(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0]
    predicted_class = class_labels[np.argmax(prediction)]
    confidence = float(np.max(prediction))

    return predicted_class, confidence

# Example Usage
img_path = 'dataset/validation/cracks/example_image.jpg'
result, confidence = predict_defect(img_path)
print(f"Predicted: {result} (Confidence: {confidence:.2f})")

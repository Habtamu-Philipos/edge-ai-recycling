# infer.py
import tensorflow as tf
import numpy as np
from PIL import Image

interpreter = tf.lite.Interpreter(model_path="../models/classifier.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def predict(img_path):
    img = Image.open(img_path).resize((224, 224))
    x = np.array(img, dtype=np.float32) / 255.0
    x = np.expand_dims(x, axis=0)
    interpreter.set_tensor(input_details[0]['index'], x)
    interpreter.invoke()
    pred = interpreter.get_tensor(output_details[0]['index'])
    classes = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
    return classes[np.argmax(pred)], np.max(pred)

print(predict("../data/raw/plastic/plastic1.jpg"))
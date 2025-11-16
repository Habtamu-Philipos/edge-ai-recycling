# convert_to_tflite.py
import tensorflow as tf
model = tf.keras.models.load_model('../models/classifier.h5')
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()
with open('../models/classifier.tflite', 'wb') as f:
    f.write(tflite_model)
print("TFLite model saved (size: {:.1f} KB)".format(len(tflite_model)/1024))
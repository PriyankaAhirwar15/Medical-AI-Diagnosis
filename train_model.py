import tensorflow as tf
from data_preprocessing import load_data
from model import create_medical_model

# 1. Prepare the Data Loader
# We tell the AI to resize every X-ray to 150x150 pixels
datagen = load_data()

train_generator = datagen.flow_from_directory(
    'data/train',
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary'
)

# 2. Create the Brain
model = create_medical_model()

# 3. Start Learning (Training)
# For now, we will just 'test' the connection
print("Starting the training process...")

# This line is the 'Teacher' telling the 'Student' to study
# We will run this for only 1 'epoch' (one full look at the data) to test it
try:
    model.fit(train_generator, epochs=1)
    print("Training test complete!")
except Exception as e:
    print(f"Waiting for images... Error: {e}")

model.save('models/medical_ai_model.h5')
print("Model saved to the 'models' folder!")
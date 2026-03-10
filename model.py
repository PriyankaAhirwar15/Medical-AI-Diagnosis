import tensorflow as tf
from tensorflow.keras import layers, models

def create_medical_model():
    # We build the model layer-by-layer like a sandwich
    model = models.Sequential([
        # Layer 1: The 'Eyes' - Looking for basic shapes in a 150x150 pixel image
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)),
        layers.MaxPooling2D((2, 2)),

        # Layer 2: Getting more detailed
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        # Layer 3: Understanding complex patterns
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        # Layer 4: Turning the image data into a single list of numbers
        layers.Flatten(),

        # Layer 5: The 'Decision Maker'
        layers.Dense(128, activation='relu'),
        
        # Layer 6: Final Output (Pneumonia or Normal?)
        # We use 'sigmoid' because it gives a probability between 0 and 1
        layers.Dense(1, activation='sigmoid')
    ])

    # Tell the model how to learn from its mistakes (the 'Optimizer')
    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    
    return model

if __name__ == "__main__":
    my_ai = create_medical_model()
    my_ai.summary()
    print("\nSUCCESS: The AI Brain has been created!")
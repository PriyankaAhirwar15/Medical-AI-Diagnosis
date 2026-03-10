import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# This function tells the AI how to "look" at our folders
def load_data():
    # We "rescale" images so the math stays between 0 and 1
    datagen = ImageDataGenerator(rescale=1./255)
    
    print("Searching for images in the 'data' folder...")
    return datagen

if __name__ == "__main__":
    loader = load_data()
    print("Data loader is ready!")
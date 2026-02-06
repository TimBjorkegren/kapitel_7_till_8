import streamlit as st
import numpy as np
from PIL import Image

from tensorflow.keras.applications.resnet50 import (
    ResNet50,
    preprocess_input,
    decode_predictions
)
from tensorflow.keras.preprocessing import image

@st.cache_resource
def load_model():
    return ResNet50(weights="imagenet")

model = load_model()

st.title("Bildklassificering med Resnet50")
st.write("Ladda upp en bild och låt modellen gissa")

uploaded_image = st.file_uploader(
    "Välj ett bildformat",
    type=["jpg", "png", "jpeg"]
)

if uploaded_image is not None:
    
    img = Image.open(uploaded_image)
    st.image(img, caption="uppladdad bild", use_container_width=True)

    img = img.resize((224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)


    predicition = model.predict(x)


    results = decode_predictions(predicition, top=3)[0]

    st.subheader("Top 3 results")
    for label, name, prob in results:
        st.write(f"**{name}** - {prob*100:.2f}&")
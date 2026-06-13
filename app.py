import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.preprocessing import image as keras_image

MODEL_PATH = Path("medicinal_plant_identification_model.keras")
CLASS_INDICES_PATH = Path("class_indices.json")

medicinal_properties = {
    'Arive-Dantu': {
        'Common Name': 'Arive Dantu',
        'Scientific Name': 'Amaranthus tristis',
        'Medicinal Properties': 'Rich in vitamins and minerals, used in traditional medicine to treat inflammation and anemia.',
        'Allergies': 'May cause allergic reactions in sensitive individuals.'
    },
    'Basale': {
        'Common Name': 'Malabar Spinach',
        'Scientific Name': 'Basella alba',
        'Medicinal Properties': 'High in vitamins A and C, used to treat diarrhea and anemia.',
        'Allergies': 'Generally considered safe, but may cause allergies in rare cases.'
    },
    'Crape_Jasmine': {
        'Common Name': 'Crape Jasmine',
        'Scientific Name': 'Tabernaemontana divaricata',
        'Medicinal Properties': 'Used in traditional medicine to treat fever, pain, and inflammation.',
        'Allergies': 'Can cause skin irritation in some individuals.'
    },
    'Curry': {
        'Common Name': 'Curry Leaf',
        'Scientific Name': 'Murraya koenigii',
        'Medicinal Properties': 'Used to treat diabetes, infections, and hair loss.',
        'Allergies': 'Rare, but possible allergic reactions include skin rash and itching.'
    },
    'Drumstick': {
        'Common Name': 'Moringa',
        'Scientific Name': 'Moringa oleifera',
        'Medicinal Properties': 'Rich in nutrients, used to treat malnutrition, inflammation, and infections.',
        'Allergies': 'Generally safe, but may cause gastrointestinal issues in some people.'
    },
    'Fenugreek': {
        'Common Name': 'Fenugreek',
        'Scientific Name': 'Trigonella foenum-graecum',
        'Medicinal Properties': 'Used to treat digestive problems, inflammation, and diabetes.',
        'Allergies': 'Can cause allergic reactions including nasal congestion, coughing, and wheezing.'
    },
    'Guava': {
        'Common Name': 'Guava',
        'Scientific Name': 'Psidium guajava',
        'Medicinal Properties': 'High in vitamin C, used to treat diarrhea, diabetes, and high blood pressure.',
        'Allergies': 'Rare, but can cause allergic reactions in some individuals.'
    },
    'Betel': {
        'Common Name': 'Betel',
        'Scientific Name': 'Piper betle',
        'Medicinal Properties': 'Used to treat digestive issues, respiratory problems, and skin infections',
        'Allergies': 'May cause allergic reactions, particularly in people with allergies to Piper species.'
    },
    'Hibiscus': {
        'Common Name': 'Hibiscus',
        'Scientific Name': 'Hibiscus rosa-sinensis',
        'Medicinal Properties': 'Used to treat high blood pressure, cholesterol, and digestive issues.',
        'Allergies': 'May cause dermatitis in some individuals.'
    },
    'Indian_Beech': {
        'Common Name': 'Pongamia',
        'Scientific Name': 'Millettia pinnata',
        'Medicinal Properties': 'Used to treat skin diseases, wounds, and inflammation.',
        'Allergies': 'May cause skin irritation and allergic reactions.'
    },
    'Indian_Mustard': {
        'Common Name': 'Mustard',
        'Scientific Name': 'Brassica juncea',
        'Medicinal Properties': 'Used to treat muscle pain, arthritis, and respiratory issues.',
        'Allergies': 'Can cause allergic reactions, particularly in people with mustard allergies.'
    },
    'Jackfruit': {
        'Common Name': 'Jackfruit',
        'Scientific Name': 'Artocarpus heterophyllus',
        'Medicinal Properties': 'Rich in vitamins and antioxidants, used to boost immunity and treat skin problems.',
        'Allergies': 'Can cause allergic reactions in people allergic to birch pollen.'
    },
    'Jamaica_Cherry-Gasagase': {
        'Common Name': 'Jamaica Cherry',
        'Scientific Name': 'Muntingia calabura',
        'Medicinal Properties': 'Used to treat respiratory problems, fever, and headaches.',
        'Allergies': 'Generally considered safe, but potential for allergic reactions exists.'
    },
    'Jamun': {
        'Common Name': 'Jamun',
        'Scientific Name': 'Syzygium cumini',
        'Medicinal Properties': 'Used to treat diabetes, digestive disorders, and skin problems.',
        'Allergies': 'Rare, but possible allergic reactions include skin rash and itching.'
    },
    'Jasmine': {
        'Common Name': 'Jasmine',
        'Scientific Name': 'Jasminum',
        'Medicinal Properties': 'Used to treat stress, anxiety, and skin problems.',
        'Allergies': 'Can cause allergic reactions, particularly in people with pollen allergies.'
    },
    'Karanda': {
        'Common Name': 'Carissa',
        'Scientific Name': 'Carissa carandas',
        'Medicinal Properties': 'Used to treat anemia, diarrhea, and fever.',
        'Allergies': 'Generally considered safe, but may cause allergic reactions in some individuals.'
    },
    'Lemon': {
        'Common Name': 'Lemon',
        'Scientific Name': 'Citrus limon',
        'Medicinal Properties': 'High in vitamin C, used to treat scurvy, digestion issues, and skin problems.',
        'Allergies': 'Can cause allergic reactions, particularly in people with citrus allergies.'
    },
    'Mango': {
        'Common Name': 'Mango',
        'Scientific Name': 'Mangifera indica',
        'Medicinal Properties': 'Rich in vitamins and antioxidants, used to boost immunity and improve digestion.',
        'Allergies': 'Can cause allergic reactions, particularly in people allergic to latex.'
    },
    'Mexican_Mint': {
        'Common Name': 'Indian Borage',
        'Scientific Name': 'Plectranthus amboinicus',
        'Medicinal Properties': 'Used to treat respiratory issues, digestive problems, and skin infections.',
        'Allergies': 'Generally considered safe, but potential for allergic reactions exists.'
    },
    'Mint': {
        'Common Name': 'Mint',
        'Scientific Name': 'Mentha',
        'Medicinal Properties': 'Used to treat digestive issues, headaches, and respiratory problems.',
        'Allergies': 'Can cause allergic reactions, particularly in people with pollen allergies.'
    },
    'Neem': {
        'Common Name': 'Neem',
        'Scientific Name': 'Azadirachta indica',
        'Medicinal Properties': 'Used to treat skin diseases, infections, and inflammation.',
        'Allergies': 'May cause skin irritation and allergic reactions.'
    },
    'Oleander': {
        'Common Name': 'Oleander',
        'Scientific Name': 'Nerium oleander',
        'Medicinal Properties': 'Used in traditional medicine to treat heart problems and skin conditions.',
        'Allergies': 'Highly toxic, can cause severe allergic reactions and poisoning.'
    },
    'Parijata': {
        'Common Name': 'Night-Flowering Jasmine',
        'Scientific Name': 'Nyctanthes arbor-tristis',
        'Medicinal Properties': 'Used to treat fever, cough, and arthritis.',
        'Allergies': 'Generally considered safe, but potential for allergic reactions exists.'
    },
    'Peepal': {
        'Common Name': 'Sacred Fig',
        'Scientific Name': 'Ficus religiosa',
        'Medicinal Properties': 'Used to treat asthma, diabetes, and digestive issues.',
        'Allergies': 'Can cause allergic reactions, particularly in people with fig allergies.'
    },
    'Pomegranate': {
        'Common Name': 'Pomegranate',
        'Scientific Name': 'Punica granatum',
        'Medicinal Properties': 'Rich in antioxidants, used to treat heart disease, inflammation, and infections.',
        'Allergies': 'Generally considered safe, but may cause allergic reactions in some individuals.'
    },
    'Rasna': {
        'Common Name': 'Vanda Orchid',
        'Scientific Name': 'Vanda tessellata',
        'Medicinal Properties': 'Used to treat rheumatism, asthma, and urinary disorders.',
        'Allergies': 'Generally considered safe, but potential for allergic reactions exists.'
    },
    'Rose_apple': {
        'Common Name': 'Rose Apple',
        'Scientific Name': 'Syzygium jambos',
        'Medicinal Properties': 'Used to treat diabetes, infections, and digestive issues.',
        'Allergies': 'Generally considered safe, but potential for allergic reactions exists.'
    },
    'Roxburgh_fig': {
        'Common Name': 'Roxburgh Fig',
        'Scientific Name': 'Ficus auriculata',
        'Medicinal Properties': 'Used to treat diabetes, skin diseases, and digestive issues.',
        'Allergies': 'Generally considered safe, but may cause allergic reactions in some individuals.'
    },
    'Sandalwood': {
        'Common Name': 'Sandalwood',
        'Scientific Name': 'Santalum album',
        'Medicinal Properties': 'Used to treat skin problems, stress, and inflammation.',
        'Allergies': 'Generally considered safe, but may cause allergic reactions in some individuals.'
    },
    'Tulsi': {
        'Common Name': 'Holy Basil',
        'Scientific Name': 'Ocimum sanctum',
        'Medicinal Properties': 'Used to treat respiratory issues, stress, and infections.',
        'Allergies': 'Generally considered safe, but potential for allergic reactions exists.'
    }
}

CLASS_NAMES = list(medicinal_properties.keys())
CLASS_LABELS = {index: label for index, label in enumerate(CLASS_NAMES)}


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    return tf.keras.models.load_model(str(MODEL_PATH))


def preprocess_image(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB")
    img = img.resize((224, 224))
    img_array = np.array(img, dtype=np.float32)
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def predict_leaf(model, img: Image.Image):
    img_array = preprocess_image(img)
    preds = model.predict(img_array)
    predicted_index = int(np.argmax(preds, axis=1)[0])
    confidence = float(np.max(preds))
    label = CLASS_LABELS.get(predicted_index, "Unknown")
    return label, confidence


def display_properties(label: str):
    props = medicinal_properties.get(label)
    if not props:
        st.warning("No medicinal properties found for this class.")
        return

    st.subheader("Medicinal Details")
    st.write(f"**Common Name:** {props['Common Name']}")
    st.write(f"**Scientific Name:** {props['Scientific Name']}")
    st.write(f"**Medicinal Properties:** {props['Medicinal Properties']}")
    st.write(f"**Allergies:** {props['Allergies']}")


def main():
    st.set_page_config(page_title="Medicinal Leaf Identification", page_icon="🌿")
    st.title("Medicinal Leaf Identification")
    st.write("Upload a leaf image and the model will predict its medicinal plant class.")

    if not MODEL_PATH.exists():
        st.error(f"Missing model file: {MODEL_PATH}")
        return

    image_file = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])
    if image_file is None:
        st.info("Choose an image file to get started.")
        return

    try:
        model = load_model()
    except Exception as exc:
        st.error(f"Could not load model: {exc}")
        return

    image_data = Image.open(image_file)
    st.image(image_data, caption="Uploaded Leaf", use_column_width=True)

    if st.button("Predict"):
        with st.spinner("Analyzing image..."):
            label, confidence = predict_leaf(model, image_data)
        st.success(f"Predicted class: **{label}**")
        st.write(f"Confidence: **{confidence * 100:.2f}%**")
        display_properties(label)


if __name__ == "__main__":
    main()

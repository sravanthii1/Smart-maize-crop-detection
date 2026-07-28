# --- Maize Leaf Disease Detection Backend ---
from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory
from werkzeug.utils import secure_filename
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os
from glob import glob
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input as mobilenet_preprocess
import cv2


# --- Configuration ---
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
MODEL_PATH = 'maize_model.h5'
# IMPORTANT: Ensure class order matches model training (see train_generator.class_indices)
# Example: {'Blight': 0, 'Common_Rust': 1, 'Gray_Leaf_Spot': 2, 'Healthy': 3} => CLASS_NAMES = ['Blight', 'Common_Rust', 'Gray_Leaf_Spot', 'Healthy']
CLASS_NAMES = ['Blight', 'Common_Rust', 'Gray_Leaf_Spot', 'Healthy']  # Updated to match training order
IMG_SIZE = (128, 128)
# threshold below which prediction is considered low-confidence / possibly unknown
CONFIDENCE_THRESHOLD = 0.60  # model softmax confidence to accept a prediction
COSINE_THRESHOLD = 0.75    # similarity to maize training images (above = maize, below = not maize)
NON_MAIZE_REJECT_THRESHOLD = 0.50  # if best similarity across ALL training images is below this, definitely not maize

# Disease -> pesticide guidance for display
RECOMMENDATIONS = {
    'Blight': [
        'Fungicide: Mancozeb - Apply at the first sign of infection. Mix 2g per liter of water. Spray every 7-10 days if conditions are favorable for disease. Wear protective clothing and avoid application during windy conditions to prevent drift.',
        'Fungicide: Azoxystrobin - Systemic fungicide effective against blight. Apply preventively or at early infection. Use 0.5-1g per liter. Rotate with other fungicides to prevent resistance. Safe for maize crops.',
        'Fungicide: Chlorothalonil - Contact fungicide for blight control. Apply 1.5-2g per liter. Do not apply within 14 days of harvest. Use with caution near water sources.'
    ],
    'Common_Rust': [
        'Fungicide: Propiconazole - Highly effective against rust diseases. Apply 0.5ml per liter at rust pustule appearance. Repeat every 10-14 days. Systemic action provides long-lasting control.',
        'Fungicide: Tebuconazole - Broad-spectrum fungicide with excellent rust control. Mix 0.75ml per liter. Apply in the evening to reduce evaporation. Monitor for resistance development.',
        'Fungicide: Myclobutanil - Preventive and curative rust treatment. Use 0.5g per liter. Rotate with other chemistries. Safe for beneficial insects when used as directed.'
    ],
    'Gray_Leaf_Spot': [
        'Fungicide: Azoxystrobin - Primary choice for GLS prevention. Apply 0.8g per liter preventively. Provides both protective and curative action. Follow resistance management guidelines.',
        'Fungicide: Boscalid - Mix with azoxystrobin for improved control. Use 1g per liter. Apply at tasseling to silking stage. Effective against resistant strains.',
        'Fungicide: Pyraclostrobin - Strobilurin fungicide for GLS. Apply 0.5ml per liter. Best results when used in integrated pest management programs.'
    ],
    'Healthy': [
        'No chemical treatment required. Focus on preventive measures: Maintain proper plant spacing for air circulation, avoid overhead irrigation, and practice crop rotation with non-host plants.',
        'Use balanced fertilization and ensure adequate soil drainage. Scout fields regularly for early disease detection. Consider resistant maize varieties for future planting.'
    ]
}

# Monthly water requirement guidance
MONTHLY_WATER_GUIDANCE = {
    'January': {
        'water_level': 'Low (40-50mm)',
        'details': 'Winter season. Minimal irrigation needed. Only water if soil moisture is critically low. Monitor rainfall.',
        'guidelines': [
            'Check soil moisture before watering',
            'Reduce irrigation frequency significantly',
            'Take advantage of winter rains/dew',
            'Avoid waterlogging in cold conditions'
        ]
    },
    'February': {
        'water_level': 'Low-Moderate (50-75mm)',
        'details': 'Late winter. Begin increasing water gradually. Prepare for growing season.',
        'guidelines': [
            'Gradually increase watering as days get longer',
            'Monitor temperature rise',
            'Prepare irrigation system for peak season',
            'Ensure good drainage'
        ]
    },
    'March': {
        'water_level': 'Moderate (75-100mm)',
        'details': 'Spring season. Planting period begins. Steady water supply needed for germination.',
        'guidelines': [
            'Ensure consistent soil moisture for seed germination (60-70%)',
            'Water 2-3 times per week depending on rainfall',
            'Apply 25-30mm per irrigation',
            'Avoid flooding which can cause seed rot'
        ]
    },
    'April': {
        'water_level': 'Moderate-High (100-125mm)',
        'details': 'Active growth phase. Seedlings need regular water. Establishment period critical.',
        'guidelines': [
            'Maintain soil moisture at 70-75%',
            'Water 3-4 times per week',
            'Apply 25mm per irrigation session',
            'Monitor for disease due to high humidity'
        ]
    },
    'May': {
        'water_level': 'High (125-150mm)',
        'details': 'Peak vegetative growth. Intense water demand. Critical growth stage.',
        'guidelines': [
            'Maintain soil moisture at 75-80%',
            'Water 4-5 times per week',
            'Apply 30-35mm per irrigation',
            'Heavy watering essential for plant growth',
            'Monitor for waterlogging'
        ]
    },
    'June': {
        'water_level': 'Very High (150-175mm)',
        'details': 'Maximum growth phase. High evapotranspiration. Highest water demand.',
        'guidelines': [
            'Maintain consistent soil moisture (80%)',
            'Water daily or every 2 days',
            'Apply 35-40mm per irrigation',
            'Watch for overwatering and root diseases',
            'Ensure excellent drainage'
        ]
    },
    'July': {
        'water_level': 'Very High (150-175mm)',
        'details': 'Continued high requirement. Tasseling period. Critical for grain development.',
        'guidelines': [
            'Maintain 75-80% soil moisture',
            'Water daily in dry periods',
            'Apply 35-40mm per irrigation',
            'This is critical stage - do not let plants stress',
            'Monitor closely during drought'
        ]
    },
    'August': {
        'water_level': 'High (125-150mm)',
        'details': 'Grain filling stage. Water still critical but demand begins to reduce.',
        'guidelines': [
            'Maintain 70-75% soil moisture',
            'Water 3-4 times per week',
            'Apply 30-35mm per irrigation',
            'Reduce water gradually as season progresses',
            'Watch for premature drying'
        ]
    },
    'September': {
        'water_level': 'Moderate-High (100-125mm)',
        'details': 'Late grain fill and maturation. Reduce water to allow proper drying.',
        'guidelines': [
            'Reduce watering frequency to 2-3 times per week',
            'Apply 25-30mm per irrigation',
            'Allow slight soil drying between irrigations',
            'Stress can improve grain quality',
            'Prepare for harvest'
        ]
    },
    'October': {
        'water_level': 'Moderate (75-100mm)',
        'details': 'Approaching harvest. Reduced water for grain maturation.',
        'guidelines': [
            'Water only 1-2 times per week',
            'Apply 20-25mm per irrigation',
            'Allow soil to dry between waterings',
            'Reduce disease risk through lower humidity',
            'Focus on harvest preparation'
        ]
    },
    'November': {
        'water_level': 'Low-Moderate (50-75mm)',
        'details': 'Post-harvest period. Minimal irrigation. Prepare for winter.',
        'guidelines': [
            'Minimal watering after harvest',
            'Monitor soil moisture only',
            'Water occasionally if very dry',
            'Prepare fields for next season',
            'Improve soil in off-season'
        ]
    },
    'December': {
        'water_level': 'Low (40-50mm)',
        'details': 'Winter period. Dormancy. Minimal water requirements.',
        'guidelines': [
            'Minimal to no irrigation',
            'Rely on rainfall and dew',
            'Ensure good drainage for winter moisture',
            'Plan for next season',
            'Field maintenance only'
        ]
    }
}

# Detailed medicine dosages
DETAILED_MEDICINE_DOSAGES = {
    'Mancozeb': {
        'disease': 'Blight',
        'type': 'Contact Fungicide',
        'dosage_per_hectare': '2-2.5 kg',
        'dosage_per_liter': '2 grams per liter',
        'spray_volume': '500-1000 liters per hectare',
        'frequency': 'Every 7-10 days (depending on disease pressure)',
        'timing': 'Start at early symptoms or preventively',
        'application_details': [
            'Mix 2g powder with small amount of water to make paste',
            'Add paste to spray tank and stir well',
            'Fill spray tank with water completely',
            'Spray thoroughly covering all leaf surfaces (top and bottom)',
            'Best applied in early morning or late evening',
            'Do not spray during rain or within 24 hours of rainfall'
        ],
        'safety': [
            'Wear protective gloves and mask during mixing',
            'Wear full protective clothing including goggles',
            'Avoid inhalation of dust',
            'Wash hands and body after application',
            'Do not apply within 14 days of harvest',
            'Store in cool, dry place away from children'
        ],
        'storage': 'Keep in sealed container away from moisture',
        'cost_estimate': '₹200-300 per kg'
    },
    'Azoxystrobin': {
        'disease': 'Blight, Gray Leaf Spot, Common Rust (preventive)',
        'type': 'Systemic Fungicide (Strobilurin)',
        'dosage_per_hectare': '0.5-1 kg',
        'dosage_per_liter': '0.5-1 gram per liter',
        'spray_volume': '500-1000 liters per hectare',
        'frequency': 'Every 7-14 days depending on weather',
        'timing': 'Use preventively or at early infection',
        'application_details': [
            'Dissolve 0.5-1g in small amount of water for spray tank',
            'Add to spray tank with water',
            'Stir until completely dissolved',
            'Ensure even distribution during spraying',
            'Apply when humidity is high (early morning preferred)',
            'Covers all leaf surfaces including undersides'
        ],
        'safety': [
            'Use gloves and protective eyewear',
            'Avoid prolonged skin contact',
            'Do not ingest or inhale product',
            'Wash hands thoroughly after handling',
            'Can be used up to 14 days before harvest',
            'Keep away from water sources during spraying'
        ],
        'storage': 'Store in cool, dry place protected from light',
        'cost_estimate': '₹400-500 per 100ml concentrate'
    },
    'Propiconazole': {
        'disease': 'Common Rust',
        'type': 'Systemic Fungicide (Triazole)',
        'dosage_per_hectare': '0.3-0.5 kg',
        'dosage_per_liter': '0.5 ml per liter (0.05%)',
        'spray_volume': '500-750 liters per hectare',
        'frequency': 'Every 10-14 days from rust pustule appearance',
        'timing': 'Apply immediately when pustules appear or preventively',
        'application_details': [
            'Measure 0.5ml concentrate using calibrated syringe',
            'Add to 1 liter of water and mix thoroughly',
            'Scale up proportionally for larger spray volumes',
            'Spray uniformly to wet all leaf surfaces',
            'Apply during cool hours to avoid phytotoxicity',
            'Best result with 2-3 sprays spaced 10-14 days apart'
        ],
        'safety': [
            'Wear long sleeves and protective gloves',
            'Avoid breathing spray mist',
            'Do not spill concentrate on skin',
            'Shower after application',
            'Minimum 10 days before harvest',
            'Not recommended near water bodies'
        ],
        'storage': 'Keep in sealed original container in shade',
        'cost_estimate': '₹600-800 per liter'
    },
    'Tebuconazole': {
        'disease': 'Common Rust, Blight',
        'type': 'Systemic Fungicide (Triazole)',
        'dosage_per_hectare': '0.75-1 kg',
        'dosage_per_liter': '0.75 ml per liter (0.075%)',
        'spray_volume': '500-1000 liters per hectare',
        'frequency': 'Every 10-14 days',
        'timing': 'Preventive or early infection',
        'application_details': [
            'Dilute 0.75ml in 1 liter water',
            'Mix well to ensure uniform distribution',
            'Can be mixed with oil for better coverage',
            'Apply in evening for better absorption',
            'Spray must cover entire plant including stem',
            'Repeat application after 10-14 days if needed'
        ],
        'safety': [
            'Use protective equipment (gloves, goggles, mask)',
            'Avoid skin contact and inhalation',
            'Keep spray away from food and water sources',
            'Wash boots and equipment after use',
            'Wait minimum 7 days before harvest',
            'Store safely away from animal feed'
        ],
        'storage': 'Room temperature in original sealed container',
        'cost_estimate': '₹700-900 per liter'
    },
    'Chlorothalonil': {
        'disease': 'Blight',
        'type': 'Contact Fungicide (Chloronitrile)',
        'dosage_per_hectare': '2-2.5 kg',
        'dosage_per_liter': '1.5-2 grams per liter (0.15-0.2%)',
        'spray_volume': '500-1000 liters per hectare',
        'frequency': 'Every 7-10 days',
        'timing': 'Preventive application ideal',
        'application_details': [
            'Mix 1.5-2g powder thoroughly with small water amount',
            'Add to spray tank and fill with water',
            'Stir continuously during spraying',
            'Spray in morning or evening (not in hot sun)',
            'Ensure good coverage of leaf undersides',
            'Use mechanical agitation to maintain suspension'
        ],
        'safety': [
            'Wear full protective gear including respirator if powder',
            'Avoid inhalation and skin contact',
            'Do not allow spray to drift to non-target plants',
            'Wash hands and face after spraying',
            'Minimum 14 days before harvest',
            'Highly toxic to aquatic life - keep away from water'
        ],
        'storage': 'Cool dry place, away from moisture and light',
        'cost_estimate': '₹250-350 per kg'
    }
}

# Disease stage descriptions
DISEASE_DESCRIPTIONS = {
    'Blight': {
        'Early': 'Small, oval lesions with distinct borders appear on lower leaves. Minor necrotic spots with minimal chlorosis. Disease progression slower at this stage.',
        'Mid': 'Larger irregular lesions spread across multiple leaves. Significant necrotic tissue with yellow halos. Disease actively progressing with moderate leaf damage.',
        'Late': 'Extensive lesioning and tissue death across entire leaf surfaces. Severe necrosis with coalescing lesions. Significant reduction in plant vigor and yield potential.'
    },
    'Common_Rust': {
        'Early': 'Small, reddish-brown pustules appear on lower leaf surface. Minimal symptom development. Few leaves affected.',
        'Mid': 'Rusty red pustules densely distributed on multiple leaves. Noticeable leaf damage and chlorosis. Disease spreading upward through canopy.',
        'Late': 'Heavy pustule coverage with complete leaf destruction in severely affected areas. Black teliospores present. Severe defoliation affecting crop productivity.'
    },
    'Gray_Leaf_Spot': {
        'Early': 'Small rectangular lesions with tan centers and dark borders appear on lower leaves. Minimal leaf area affected.',
        'Mid': 'Rectangular lesions increase in size and number. Multiple leaves show significant damage. Noticeable gray appearance in lesion centers.',
        'Late': 'Extensive coalescing lesions covering large leaf areas. Severe premature leaf senescence. Critical loss of photosynthetic capacity.'
    },
    'Healthy': {
        'Healthy': 'Leaf displays normal green coloration with no visible lesions, discoloration, or disease symptoms. Vigorous plant growth and normal physiology.'
    }
}

# Disease stage recommendations by stage
STAGE_TREATMENTS = {
    'Early': 'Intervention at early stage is highly effective. Apply preventive fungicides immediately to stop disease progression. Early treatment significantly reduces fungicide costs and minimizes yield loss.',
    'Mid': 'Disease is actively spreading. More aggressive fungicide application required. Consider tank mix combinations and increase spray frequency to 7-10 days. Monitor weather for optimal spray conditions.',
    'Late': 'Disease is advanced with significant plant damage. Focus on remaining healthy tissue. Higher fungicide concentrations may be needed. Begin planning for next season with resistant varieties and crop rotation.'
}



def get_pesticide_recommendations(disease_key):
    if not disease_key:
        return ['Unable to identify disease confidently. Consult local extension services for next steps.']
    return RECOMMENDATIONS.get(
        disease_key,
        ['No specific recommendation available for this disease; please consult a crop protection specialist.']
    )

# --- Flask App Setup ---
app = Flask(__name__, static_folder="static")
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.secret_key = 'supersecretkey'  # Needed for flashing messages

# --- Ensure upload folder exists ---
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# --- Load Model Once at Startup ---
# mobile net model for computing image embeddings (used for similarity/out-of-distribution checks)
SIM_MODEL = None

def init_similarity_model():
    global SIM_MODEL
    if SIM_MODEL is None:
        SIM_MODEL = MobileNetV2(weights='imagenet', include_top=False, pooling='avg', input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
        print("Similarity feature extractor initialized.")


def extract_features(img_path):
    # convert image file to vector using MobileNetV2 preprocessing
    img = Image.open(img_path).convert('RGB').resize(IMG_SIZE)
    arr = np.array(img).astype('float32')
    arr = np.expand_dims(arr, axis=0)
    arr = mobilenet_preprocess(arr)
    feat = SIM_MODEL.predict(arr)
    return feat.flatten()


def load_maize_model():
    try:
        model = load_model(MODEL_PATH)
        print("Model loaded successfully.")
        # Print warning if class names likely don't match training indices
        if hasattr(model, 'class_indices'):
            print("Model class_indices:", model.class_indices)
        print("Prediction class order:", CLASS_NAMES)
        print("If predictions are wrong, check that CLASS_NAMES matches the order used in training (see train_generator.class_indices).\n")
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

# initialize both models once
init_similarity_model()
model = load_maize_model()  # Loaded only once

# --- Utility: Check allowed file ---
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# --- Utility: Preprocess image for prediction ---
def preprocess_image(filepath):
    # Ensure preprocessing matches training: RGB, 128x128, rescale 1./255
    img = image.load_img(filepath, target_size=IMG_SIZE, color_mode='rgb')
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array.astype('float32') / 255.0  # Normalize to [0,1]
    return img_array

# --- Utility: Analyze disease severity/stage ---
def analyze_disease_severity(filepath, disease_key):
    """
    Analyzes image to determine disease stage: Early, Mid, or Late
    Based on color distribution, affected area, and symptom intensity
    """
    if disease_key == 'Healthy':
        return 'Healthy'
    
    try:
        # Load image using cv2
        img_cv = cv2.imread(filepath)
        img_bgr = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
        
        # Convert RGB to HSV using cv2
        img_hsv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2HSV)
        
        # Extract channels
        saturation = img_hsv[:,:,1].astype(float) / 255.0
        value = img_hsv[:,:,2].astype(float) / 255.0
        hue = img_hsv[:,:,0].astype(float) / 180.0  # Hue in OpenCV is 0-180
        
        # Calculate affected area (low saturation = disease symptoms)
        # Healthy tissue has high saturation (green), disease has lower saturation (brown/gray)
        affected_mask = saturation < 0.3  # Low saturation indicates disease
        affected_percentage = np.sum(affected_mask) / (img_hsv.shape[0] * img_hsv.shape[1]) * 100
        
        # Analyze necrotic tissue (dark areas)
        necrotic_mask = value < 0.3  # Very dark areas = necrosis
        necrotic_percentage = np.sum(necrotic_mask) / (img_hsv.shape[0] * img_hsv.shape[1]) * 100
        
        # Calculate lesion spread (continuous dark regions)
        # Determine stage based on affected area percentages
        total_disease_coverage = affected_percentage + necrotic_percentage
        
        # Stage classification thresholds (adjusted based on disease type)
        if disease_key == 'Common_Rust':
            # Rust pustules are more localized
            if total_disease_coverage < 15:
                return 'Early'
            elif total_disease_coverage < 35:
                return 'Mid'
            else:
                return 'Late'
        elif disease_key == 'Gray_Leaf_Spot':
            # GLS creates distinct rectangular lesions
            if total_disease_coverage < 12:
                return 'Early'
            elif total_disease_coverage < 30:
                return 'Mid'
            else:
                return 'Late'
        else:  # Blight
            # Blight spreads more aggressively
            if total_disease_coverage < 18:
                return 'Early'
            elif total_disease_coverage < 40:
                return 'Mid'
            else:
                return 'Late'
                
    except Exception as e:
        print(f"Error analyzing disease severity: {e}")
        return 'Mid'  # Default to Mid if analysis fails

# --- Home Route: Upload Form & Result Display ---
@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    filename = None
    if request.method == 'POST':
        # Check if file part is present
        if 'file' not in request.files:
            flash('No file part in the request.')
            return redirect(request.url)
        file = request.files['file']
        # If user does not select file
        if file.filename == '':
            flash('No file selected.')
            return redirect(request.url)
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            # Redirect to prediction route
            return redirect(url_for('predict', filename=filename))
        else:
            flash('Allowed file types: png, jpg, jpeg')
            return redirect(request.url)
    return render_template('index.html', prediction=prediction, filename=filename)

# --- Route to serve uploaded files ---
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

# --- Prediction Route ---
@app.route('/predict')
def predict():
    filename = request.args.get('filename')
    if not filename:
        flash('No file uploaded for prediction.')
        return redirect(url_for('index'))
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if not os.path.exists(filepath):
        flash('File not found.')
        return redirect(url_for('index'))

    # ---------------------------------------------------------------
    # STEP 1: Check if image looks like a maize leaf at all
    #         Compare uploaded image against ALL training images.
    #         If max similarity across entire dataset is too low,
    #         it is not a maize leaf — reject immediately.
    # ---------------------------------------------------------------
    from numpy import dot
    from numpy.linalg import norm
    def cosine_sim(a, b):
        return dot(a, b) / (norm(a) * norm(b) + 1e-8)

    try:
        uploaded_vec = extract_features(filepath)
    except Exception as e:
        print(f"Feature extraction error: {e}")
        flash('Could not process image. Please try again.')
        return redirect(url_for('index'))

    # Find best similarity across all training images (all classes)
    max_overall_sim = -1
    best_class_sim = None
    per_class_max = {}

    data_dir = 'data'
    for disease in CLASS_NAMES:
        files = glob(os.path.join(data_dir, disease, '*'))
        class_max = -1
        for f in files[:50]:
            try:
                vec = extract_features(f)
                sim = cosine_sim(uploaded_vec, vec)
                if sim > class_max:
                    class_max = sim
            except Exception:
                continue
        per_class_max[disease] = class_max
        if class_max > max_overall_sim:
            max_overall_sim = class_max
            best_class_sim = disease

    print(f"Per-class max similarity: {per_class_max}")
    print(f"Overall max similarity: {max_overall_sim:.4f} (reject threshold: {NON_MAIZE_REJECT_THRESHOLD})")

    # If image is not similar to ANY maize leaf in training data → reject
    if max_overall_sim < NON_MAIZE_REJECT_THRESHOLD:
        print(f"REJECTED as non-maize: max_sim={max_overall_sim:.4f}")
        return render_template(
            'results.html',
            not_maize=True,
            filename=filename,
            prediction=None,
            disease_key=None,
            disease_stage=None,
            stage_description=None,
            stage_treatment=None,
            pesticide_recommendations=None
        )

    # ---------------------------------------------------------------
    # STEP 2: Image looks like a maize leaf — run disease model
    # ---------------------------------------------------------------
    prediction = None
    disease_key = None

    if model is not None:
        try:
            img_array = preprocess_image(filepath)
            preds = model.predict(img_array)
            print(f"Raw prediction probabilities: {preds}")
            pred_idx = int(np.argmax(preds, axis=1)[0])
            confidence = float(preds[0][pred_idx])
            pred_label = CLASS_NAMES[pred_idx]
            print(f"Model prediction: {pred_label} ({confidence:.2f} confidence)")

            if confidence >= CONFIDENCE_THRESHOLD:
                prediction = pred_label
                disease_key = pred_label
            else:
                # Model not confident — fall back to similarity winner
                print(f"Low model confidence ({confidence:.2f}), using similarity fallback.")
                prediction = best_class_sim
                disease_key = best_class_sim
        except Exception as e:
            print(f"Model prediction error: {e}")
            # Fall back to similarity winner
            prediction = best_class_sim
            disease_key = best_class_sim
    else:
        # No model loaded — use similarity winner
        print("No model loaded, using similarity result.")
        prediction = best_class_sim
        disease_key = best_class_sim

    # ---------------------------------------------------------------
    # STEP 3: Build results
    # ---------------------------------------------------------------
    pesticide_recommendations = get_pesticide_recommendations(disease_key)

    disease_stage = None
    stage_description = None
    stage_treatment = None
    if disease_key and disease_key != 'Healthy':
        disease_stage = analyze_disease_severity(filepath, disease_key)
        stage_description = DISEASE_DESCRIPTIONS.get(disease_key, {}).get(disease_stage, 'Disease detected.')
        stage_treatment = STAGE_TREATMENTS.get(disease_stage, '')
    else:
        disease_stage = 'Healthy'
        stage_description = DISEASE_DESCRIPTIONS.get('Healthy', {}).get('Healthy', 'Plant appears healthy.')

    return render_template(
        'results.html',
        not_maize=False,
        prediction=prediction,
        filename=filename,
        disease_key=disease_key,
        disease_stage=disease_stage,
        stage_description=stage_description,
        stage_treatment=stage_treatment,
        pesticide_recommendations=pesticide_recommendations
    )

# --- Main Entrypoint ---
if __name__ == '__main__':
    app.run(debug=True)
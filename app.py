import os
import io
import json
from datetime import datetime
import cv2
import numpy as np
import joblib
from flask import Flask, render_template, request, jsonify, flash
from werkzeug.utils import secure_filename
from skimage.feature import hog
from PIL import Image
try:
    import tensorflow as tf
except ImportError:
    tf = None

app = Flask(__name__)
app.secret_key = 'super_secret_key_brain_tumor_detection'

# Configuration
UPLOAD_FOLDER = os.path.join(app.root_path, 'static', 'uploads')
REPORTS_FOLDER = os.path.join(app.root_path, 'reports')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORTS_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# Model Path Setup
SVM_MODEL_PATH = os.path.join(app.root_path, 'models', 'svm_model.joblib')
CNN_MODEL_PATH = os.path.join(app.root_path, 'models', 'model.h5')

# Standardized labels used across the application
CLASSES = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']

# Model-specific class orders
# SVM follows the CLASSES order directly [0:Glioma, 1:Meningioma, 2:No Tumor, 3:Pituitary]
SVM_CLASSES = CLASSES
# CNN follows: 0:notumor, 1:glioma, 2:pituitary, 3:meningioma
CNN_CLASSES = ['No Tumor', 'Glioma', 'Pituitary', 'Meningioma']

# Attempt to load models globally
svm_model = None
cnn_model = None

try:
    if os.path.exists(SVM_MODEL_PATH):
        svm_model = joblib.load(SVM_MODEL_PATH)
        print("SVM Model loaded successfully.")
    if tf and os.path.exists(CNN_MODEL_PATH):
        cnn_model = tf.keras.models.load_model(CNN_MODEL_PATH)
        print("CNN Model loaded successfully.")
except Exception as e:
    print(f"Error loading models: {e}")


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_path, target_size=(128, 128)):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Failed to read image.")
    img = cv2.resize(img, target_size)
    features = hog(
        img,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys'
    )
    return features.reshape(1, -1)

def preprocess_image_cnn(image_path, target_size=(128, 128)):
    """Preprocess image for CNN (RGB, normalized)."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Failed to read image.")
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size)
    img = img.astype('float32') / 255.0
    return np.expand_dims(img, axis=0)

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    selected_model_type = request.form.get('model_pipeline', 'svm')
    
    # Selection logic
    if selected_model_type == 'cnn':
        if cnn_model is None:
            return jsonify({'error': 'CNN Model not loaded. Check models/model.h5'}), 500
        current_model = cnn_model
        model_name_display = "CNN Transfer Learning"
    else:
        if svm_model is None:
            return jsonify({'error': 'SVM Model not loaded. Check models/svm_model.joblib'}), 500
        current_model = svm_model
        model_name_display = "SVM HOG Pipeline"

    # Retrieve form data
    patient_name = request.form.get('patientName', 'Unknown')
    patient_age = request.form.get('patientAge', 'N/A')
    patient_gender = request.form.get('patientGender', 'N/A')
    symptoms = request.form.get('symptoms', 'None reported')
    preset_language = request.form.get('preset_language', 'English')
    
    # Image handling
    if 'mri_image' not in request.files:
        return jsonify({'error': 'No file part provided'}), 400
        
    file = request.files['mri_image']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
        
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        try:
            # Branch processing and prediction
            if selected_model_type == 'cnn':
                processed_input = preprocess_image_cnn(file_path)
                preds = current_model.predict(processed_input)[0]
                # Convert to percentages using CNN-specific order
                probabilities = {CNN_CLASSES[i]: round(float(preds[i]) * 100, 2) for i in range(len(CNN_CLASSES))}
                pred_idx = np.argmax(preds)
                predicted_class = CNN_CLASSES[pred_idx]
                confidence_score = f"{round(float(preds[pred_idx]) * 100, 2)}%"
            else:
                features = preprocess_image(file_path)
                # Check prediction format (index vs name)
                prediction_result = current_model.predict(features)[0]
                if isinstance(prediction_result, (int, np.integer)) and 0 <= prediction_result < len(SVM_CLASSES):
                    predicted_class = SVM_CLASSES[prediction_result]
                else:
                    predicted_class = str(prediction_result)

                # Probabilities extraction
                probabilities = {}
                confidence_val = 0
                if hasattr(current_model, "predict_proba"):
                    probs = current_model.predict_proba(features)[0]
                    confidence_val = np.max(probs)
                    for i, prob in enumerate(probs):
                        class_name = SVM_CLASSES[i] if i < len(SVM_CLASSES) else f"Class_{i}"
                        probabilities[class_name] = round(prob * 100, 2)
                elif hasattr(current_model, "decision_function"):
                    df = current_model.decision_function(features)[0]
                    exp_scores = np.exp(df - np.max(df))
                    norm_probs = exp_scores / exp_scores.sum()
                    confidence_val = np.max(norm_probs)
                    for i, prob in enumerate(norm_probs):
                        class_name = SVM_CLASSES[i] if i < len(SVM_CLASSES) else f"Class_{i}"
                        probabilities[class_name] = round(prob * 100, 2)
                
                confidence_score = f"{round(confidence_val * 100, 2)}%"
            
            # Multilingual Clinical Narrative Report Generator
            tumor_info = {
                'Glioma': {
                    'en': ('Gliomas are tumors that arise from glial cells in the brain. They are the most common type of primary brain tumor.', 
                           'Urgent referral to neuro-oncology for biopsy and staging. Surgical resection, radiation therapy, or chemotherapy may be indicated.', 'High'),
                    'hi': ('ग्लियोमा मस्तिष्क में ग्लियल कोशिकाओं से उत्पन्न होने वाले ट्यूमर हैं। ये प्राथमिक मस्तिष्क ट्यूमर का सबसे सामान्य प्रकार हैं।',
                           'बायोप्सी और स्टेजिंग के लिए न्यूरो-ऑन्कोलॉजी में तत्काल रेफरल। शल्य चिकित्सा, विकिरण चिकित्सा या कीमोथेरेपी का संकेत दिया जा सकता है।', 'उच्च'),
                },
                'Meningioma': {
                    'en': ('Meningiomas are typically slow-growing tumors arising from the meninges. Most are benign (WHO Grade I).',
                           'Follow-up imaging in 3-6 months recommended. Neurosurgical consultation for possible resection if symptomatic.', 'Moderate'),
                    'hi': ('मेनिंजियोमा आमतौर पर मेनिन्जेस से उत्पन्न होने वाले धीमी गति से बढ़ने वाले ट्यूमर हैं। अधिकांश सौम्य (WHO ग्रेड I) होते हैं।',
                           '3-6 महीनों में अनुवर्ती इमेजिंग की सिफारिश की जाती है। लक्षणात्मक होने पर संभावित शल्य चिकित्सा के लिए न्यूरोसर्जिकल परामर्श।', 'मध्यम'),
                },
                'Pituitary': {
                    'en': ('Pituitary adenomas are benign tumors of the pituitary gland. They may cause hormonal imbalances and visual disturbances.',
                           'Endocrinological evaluation recommended. Hormonal panel should be obtained. Transsphenoidal surgery may be considered.', 'Moderate'),
                    'hi': ('पिट्यूटरी एडेनोमा पिट्यूटरी ग्रंथि के सौम्य ट्यूमर हैं। ये हार्मोनल असंतुलन और दृश्य गड़बड़ी का कारण बन सकते हैं।',
                           'एंडोक्राइनोलॉजिकल मूल्यांकन की सिफारिश की जाती है। हार्मोनल पैनल प्राप्त किया जाना चाहिए। ट्रांसस्फेनोइडल सर्जरी पर विचार किया जा सकता है।', 'मध्यम'),
                },
                'No Tumor': {
                    'en': ('No significant intracranial mass lesion or abnormal enhancement was detected on the submitted MRI sequences.',
                           'Routine clinical follow-up as deemed appropriate. If symptoms persist, consider repeat imaging in 6-12 months.', 'Low'),
                    'hi': ('प्रस्तुत MRI अनुक्रमों पर कोई महत्वपूर्ण इंट्राक्रैनियल मास घाव या असामान्य वृद्धि का पता नहीं चला।',
                           'उचित समझे जाने पर नियमित नैदानिक अनुवर्ती। यदि लक्षण बने रहते हैं तो 6-12 महीनों में दोबारा इमेजिंग पर विचार करें।', 'कम'),
                }
            }

            # Language-specific UI labels
            labels = {
                'English': {'title': '📋 Clinical Radiology Report', 'age': 'Patient Age', 'gender': 'Gender', 'symptoms': 'Presenting Symptoms', 'modality': 'Modality', 'mri_text': 'MRI Brain (Axial Sequences)', 'years': 'years', 'findings': '🔬 Findings', 'findings_text': 'Automated classification via SVM pipeline identifies the diagnostic impression as', 'confidence_text': 'with a confidence metric of', 'risk': '📊 Risk Assessment', 'severity_label': 'Severity Level', 'rec': '💡 Recommendation', 'disc': '⚠️ Disclaimer', 'disc_text': 'This report is generated by an automated ML diagnostic system for preliminary screening only. All findings must be validated by a qualified radiologist.'},
                'Hindi': {'title': '📋 नैदानिक रेडियोलॉजी रिपोर्ट', 'age': 'रोगी की आयु', 'gender': 'लिंग', 'symptoms': 'प्रस्तुत लक्षण', 'modality': 'जांच पद्धति', 'mri_text': 'MRI मस्तिष्क (अक्षीय अनुक्रम)', 'years': 'वर्ष', 'findings': '🔬 निष्कर्ष', 'findings_text': 'SVM पाइपलाइन के माध्यम से स्वचालित वर्गीकरण नैदानिक निदान की पहचान करता है:', 'confidence_text': 'विश्वास मेट्रिक के साथ:', 'risk': '📊 जोखिम मूल्यांकन', 'severity_label': 'गंभीरता स्तर', 'rec': '💡 सिफारिश', 'disc': '⚠️ अस्वीकरण', 'disc_text': 'यह रिपोर्ट केवल प्रारंभिक जांच के लिए एक स्वचालित ML डायग्नोस्टिक सिस्टम द्वारा उत्पन्न की गई है। सभी निष्कर्षों को एक योग्य रेडियोलॉजिस्ट द्वारा मान्य किया जाना चाहिए।'},
                'Bengali': {'title': '📋 ক্লিনিক্যাল রেডিওলজি রিপোর্ট', 'age': 'রোগীর বয়স', 'gender': 'লিঙ্গ', 'symptoms': 'উপস্থাপিত লক্ষণ', 'modality': 'পদ্ধতি', 'mri_text': 'MRI মস্তিষ্ক', 'years': 'বছর', 'findings': '🔬 ফলাফল', 'findings_text': 'SVM পাইপলাইনের মাধ্যমে স্বয়ংক্রিয় শ্রেণীবিভাগ ডায়াগনস্টিক ইমপ্রেশন চিহ্নিত করে:', 'confidence_text': 'আত্মবিশ্বাস মেট্রিক সহ:', 'risk': '📊 ঝুঁকি মূল্যায়ন', 'severity_label': 'তীব্রতার মাত্রা', 'rec': '💡 সুপারিশ', 'disc': '⚠️ দাবিত্যাগ', 'disc_text': 'এই রিপোর্টটি শুধুমাত্র প্রাথমিক স্ক্রিনিংয়ের জন্য একটি স্বয়ংক্রিয় ML ডায়াগনস্টিক সিস্টেম দ্বারা তৈরি।'},
                'Telugu': {'title': '📋 క్లినికల్ రేడియాలజీ రిపోర్ట్', 'age': 'రోగి వయస్సు', 'gender': 'లింగం', 'symptoms': 'లక్షణాలు', 'modality': 'పద్ధతి', 'mri_text': 'MRI మెదడు', 'years': 'సంవత్సరాలు', 'findings': '🔬 ఫలితాలు', 'findings_text': 'SVM పైప్‌లైన్ ద్వారా ఆటోమేటెడ్ వర్గీకరణ:', 'confidence_text': 'నమ్మకం మెట్రిక్‌తో:', 'risk': '📊 రిస్క్ అసెస్‌మెంట్', 'severity_label': 'తీవ్రత స్థాయి', 'rec': '💡 సిఫార్సు', 'disc': '⚠️ నిరాకరణ', 'disc_text': 'ఈ నివేదిక ప్రాథమిక స్క్రీనింగ్ కోసం మాత్రమే ML వ్యవస్థ ద్వారా రూపొందించబడింది.'},
                'Marathi': {'title': '📋 क्लिनिकल रेडिओलॉजी अहवाल', 'age': 'रुग्णाचे वय', 'gender': 'लिंग', 'symptoms': 'लक्षणे', 'modality': 'पद्धत', 'mri_text': 'MRI मेंदू', 'years': 'वर्षे', 'findings': '🔬 निष्कर्ष', 'findings_text': 'SVM पाइपलाइनद्वारे स्वयंचलित वर्गीकरण:', 'confidence_text': 'आत्मविश्वास मेट्रिकसह:', 'risk': '📊 जोखीम मूल्यांकन', 'severity_label': 'तीव्रता पातळी', 'rec': '💡 शिफारस', 'disc': '⚠️ अस्वीकरण', 'disc_text': 'हा अहवाल केवळ प्राथमिक तपासणीसाठी स्वयंचलित ML प्रणालीद्वारे तयार केला गेला आहे.'},
                'Tamil': {'title': '📋 மருத்துவ கதிரியக்க அறிக்கை', 'age': 'நோயாளி வயது', 'gender': 'பாலினம்', 'symptoms': 'அறிகுறிகள்', 'modality': 'முறை', 'mri_text': 'MRI மூளை', 'years': 'ஆண்டுகள்', 'findings': '🔬 கண்டுபிடிப்புகள்', 'findings_text': 'SVM மூலம் தானியங்கி வகைப்பாடு:', 'confidence_text': 'நம்பிக்கை அளவீடு:', 'risk': '📊 ஆபத்து மதிப்பீடு', 'severity_label': 'தீவிரம் நிலை', 'rec': '💡 பரிந்துரை', 'disc': '⚠️ மறுப்பு', 'disc_text': 'இந்த அறிக்கை ஆரம்ப பரிசோதனைக்காக மட்டுமே ML அமைப்பால் உருவாக்கப்பட்டது.'},
                'Urdu': {'title': '📋 طبی ریڈیالوجی رپورٹ', 'age': 'مریض کی عمر', 'gender': 'جنس', 'symptoms': 'علامات', 'modality': 'طریقہ', 'mri_text': 'MRI دماغ', 'years': 'سال', 'findings': '🔬 نتائج', 'findings_text': 'SVM پائپ لائن کے ذریعے خودکار درجہ بندی:', 'confidence_text': 'اعتماد میٹرک کے ساتھ:', 'risk': '📊 خطرے کی تشخیص', 'severity_label': 'شدت کی سطح', 'rec': '💡 سفارش', 'disc': '⚠️ دستبرداری', 'disc_text': '.یہ رپورٹ صرف ابتدائی اسکریننگ کے لیے ML سسٹم کے ذریعے تیار کی گئی ہے'},
                'Gujarati': {'title': '📋 ક્લિનિકલ રેડિયોલોજી રિપોર્ટ', 'age': 'દર્દીની ઉંમર', 'gender': 'લિંગ', 'symptoms': 'લક્ષણો', 'modality': 'પદ્ધતિ', 'mri_text': 'MRI મગજ', 'years': 'વર્ષ', 'findings': '🔬 તારણો', 'findings_text': 'SVM પાઇપલાઇન દ્વારા સ્વચાલિત વર્ગીકરણ:', 'confidence_text': 'વિશ્વાસ મેટ્રિક સાથે:', 'risk': '📊 જોખમ આકારણી', 'severity_label': 'ગંભીરતા સ્તર', 'rec': '💡 ભલામણ', 'disc': '⚠️ અસ્વીકરણ', 'disc_text': 'આ અહેવાલ ફક્ત પ્રાથમિક તપાસ માટે ML સિસ્ટમ દ્વારા બનાવવામાં આવ્યો છે.'},
                'Kannada': {'title': '📋 ಕ್ಲಿನಿಕಲ್ ರೇಡಿಯಾಲಜಿ ವರದಿ', 'age': 'ರೋಗಿಯ ವಯಸ್ಸು', 'gender': 'ಲಿಂಗ', 'symptoms': 'ಲಕ್ಷಣಗಳು', 'modality': 'ವಿಧಾನ', 'mri_text': 'MRI ಮೆದುಳು', 'years': 'ವರ್ಷಗಳು', 'findings': '🔬 ಸಂಶೋಧನೆಗಳು', 'findings_text': 'SVM ಮೂಲಕ ಸ್ವಯಂಚಾಲಿತ ವರ್ಗೀಕರಣ:', 'confidence_text': 'ವಿಶ್ವಾಸ ಮೆಟ್ರಿಕ್:', 'risk': '📊 ಅಪಾಯ ಮೌಲ್ಯಮಾಪನ', 'severity_label': 'ತೀವ್ರತೆ ಮಟ್ಟ', 'rec': '💡 ಶಿಫಾರಸು', 'disc': '⚠️ ಹಕ್ಕುತ್ಯಾಗ', 'disc_text': 'ಈ ವರದಿ ಪ್ರಾಥಮಿಕ ತಪಾಸಣೆಗಾಗಿ ಮಾತ್ರ ML ವ್ಯವಸ್ಥೆಯಿಂದ ರಚಿಸಲಾಗಿದೆ.'},
                'Odia': {'title': '📋 କ୍ଲିନିକାଲ ରେଡିଓଲୋଜି ରିପୋର୍ଟ', 'age': 'ରୋଗୀର ବୟସ', 'gender': 'ଲିଙ୍ଗ', 'symptoms': 'ଲକ୍ଷଣ', 'modality': 'ପଦ୍ଧତି', 'mri_text': 'MRI ମସ୍ତିଷ୍କ', 'years': 'ବର୍ଷ', 'findings': '🔬 ଫଳାଫଳ', 'findings_text': 'SVM ପାଇପଲାଇନ ମାଧ୍ୟମରେ ସ୍ୱୟଂଚାଳିତ ଶ୍ରେଣୀକରଣ:', 'confidence_text': 'ବିଶ୍ୱାସ ମେଟ୍ରିକ୍ ସହ:', 'risk': '📊 ଝୁଙ୍କି ମୂଲ୍ୟାଙ୍କନ', 'severity_label': 'ତୀବ୍ରତା ସ୍ତର', 'rec': '💡 ସୁପାରିଶ', 'disc': '⚠️ ପ୍ରତ୍ୟାଖ୍ୟାନ', 'disc_text': 'ଏହି ରିପୋର୍ଟ କେବଳ ପ୍ରାଥମିକ ସ୍କ୍ରିନିଂ ପାଇଁ ML ସିଷ୍ଟମ ଦ୍ୱାରା ପ୍ରସ୍ତୁତ।'},
                'Malayalam': {'title': '📋 ക്ലിനിക്കൽ റേഡിയോളജി റിപ്പോർട്ട്', 'age': 'രോഗിയുടെ പ്രായം', 'gender': 'ലിംഗം', 'symptoms': 'ലക്ഷണങ്ങൾ', 'modality': 'രീതി', 'mri_text': 'MRI തലച്ചോറ്', 'years': 'വയസ്സ്', 'findings': '🔬 കണ്ടെത്തലുകൾ', 'findings_text': 'SVM പൈപ്പ്‌ലൈൻ വഴി സ്വയമേവ തരംതിരിക്കൽ:', 'confidence_text': 'ആത്മവിശ്വാസ മെട്രിക്:', 'risk': '📊 റിസ്ക് വിലയിരുത്തൽ', 'severity_label': 'തീവ്രത നില', 'rec': '💡 ശുപാർശ', 'disc': '⚠️ നിരാകരണം', 'disc_text': 'ഈ റിപ്പോർട്ട് പ്രാഥമിക സ്ക്രീനിംഗിനായി മാത്രം ML സിസ്റ്റം സൃഷ്ടിച്ചതാണ്.'},
                'Punjabi': {'title': '📋 ਕਲੀਨਿਕਲ ਰੇਡੀਓਲੋਜੀ ਰਿਪੋਰਟ', 'age': 'ਮਰੀਜ਼ ਦੀ ਉਮਰ', 'gender': 'ਲਿੰਗ', 'symptoms': 'ਲੱਛਣ', 'modality': 'ਢੰਗ', 'mri_text': 'MRI ਦਿਮਾਗ', 'years': 'ਸਾਲ', 'findings': '🔬 ਨਤੀਜੇ', 'findings_text': 'SVM ਪਾਈਪਲਾਈਨ ਰਾਹੀਂ ਆਟੋਮੈਟਿਕ ਵਰਗੀਕਰਨ:', 'confidence_text': 'ਭਰੋਸੇ ਦੇ ਮੈਟ੍ਰਿਕ ਨਾਲ:', 'risk': '📊 ਜੋਖਮ ਮੁਲਾਂਕਣ', 'severity_label': 'ਗੰਭੀਰਤਾ ਪੱਧਰ', 'rec': '💡 ਸਿਫ਼ਾਰਸ਼', 'disc': '⚠️ ਬੇਦਾਅਵਾ', 'disc_text': 'ਇਹ ਰਿਪੋਰਟ ਸਿਰਫ਼ ਸ਼ੁਰੂਆਤੀ ਸਕ੍ਰੀਨਿੰਗ ਲਈ ML ਸਿਸਟਮ ਦੁਆਰਾ ਤਿਆਰ ਕੀਤੀ ਗਈ ਹੈ।'},
            }

            # Get labels for selected language (fallback to English)
            L = labels.get(preset_language, labels['English'])
            
            # Get tumor info in language (fallback to English)
            tumor_data = tumor_info.get(predicted_class, tumor_info['No Tumor'])
            lang_key = 'hi' if preset_language == 'Hindi' else 'en'
            desc, rec, sev = tumor_data.get(lang_key, tumor_data['en'])
            
            severity_color = '#dc2626' if 'High' in sev or 'उच्च' in sev else '#f59e0b' if 'Moderate' in sev or 'मध्यम' in sev else '#16a34a'

            report_text = f"""
<h3>{L['title']}</h3>
<table style="width:100%; border-collapse:collapse; margin-bottom:1rem;">
<tr><td style="padding:8px 0; border-bottom:1px solid #e2e8f0; font-weight:600; width:40%;">{L['age']}</td><td style="padding:8px 0; border-bottom:1px solid #e2e8f0;">{patient_age} {L['years']}</td></tr>
<tr><td style="padding:8px 0; border-bottom:1px solid #e2e8f0; font-weight:600;">{L['gender']}</td><td style="padding:8px 0; border-bottom:1px solid #e2e8f0;">{patient_gender}</td></tr>
<tr><td style="padding:8px 0; border-bottom:1px solid #e2e8f0; font-weight:600;">{L['symptoms']}</td><td style="padding:8px 0; border-bottom:1px solid #e2e8f0;">{symptoms}</td></tr>
<tr><td style="padding:8px 0; border-bottom:1px solid #e2e8f0; font-weight:600;">{L['modality']}</td><td style="padding:8px 0; border-bottom:1px solid #e2e8f0;">{L['mri_text']}</td></tr>
</table>

<h4>{L['findings']}</h4>
<p>{L['findings_text']} <strong>{predicted_class}</strong> {L['confidence_text']} <strong>{confidence_score}</strong></p>
<p>{desc}</p>

<h4>{L['risk']}</h4>
<p>{L['severity_label']}: <strong style="color: {severity_color};">{sev}</strong></p>

<h4>{L['rec']}</h4>
<p>{rec}</p>

<h4>{L['disc']}</h4>
<p style="font-size:0.85rem; color:#64748b;">{L['disc_text']}</p>
"""
            narrative_html = report_text

            result_payload = {
                'success': True,
                'patientDetails': {
                    'name': patient_name,
                    'age': patient_age,
                    'gender': patient_gender,
                    'symptoms': symptoms
                },
                'prediction': predicted_class,
                'confidence': confidence_score,
                'probabilities': probabilities,
                'image_url': f'/static/uploads/{filename}',
                'narrative_html': narrative_html,
                'model_used': model_name_display
            }

            # Save report to local /reports/ folder
            try:
                report_id = datetime.now().strftime('%Y%m%d_%H%M%S')
                report_data = {
                    'id': report_id,
                    'timestamp': datetime.now().isoformat(),
                    'patient_name': patient_name,
                    'patient_age': patient_age,
                    'patient_gender': patient_gender,
                    'symptoms': symptoms,
                    'prediction': predicted_class,
                    'confidence': confidence_score,
                    'probabilities': probabilities,
                    'image_url': f'/static/uploads/{filename}',
                    'narrative_html': narrative_html,
                    'model_used': model_name_display
                }
                report_path = os.path.join(REPORTS_FOLDER, f'{report_id}.json')
                with open(report_path, 'w', encoding='utf-8') as f:
                    json.dump(report_data, f, ensure_ascii=False, indent=2)
            except Exception as save_err:
                print(f"Report save error: {save_err}")

            return jsonify(result_payload)
            
        except Exception as e:
            print("Prediction Runtime Error:", e)
            return jsonify({'error': f'Failed to run prediction: {str(e)}'}), 500
    else:
        return jsonify({'error': 'Invalid file format. Please upload a PNG, JPG, or JPEG file.'}), 400


@app.route('/api/history', methods=['GET'])
def get_history():
    """Return list of all saved reports, newest first."""
    reports = []
    for f in sorted(os.listdir(REPORTS_FOLDER), reverse=True):
        if f.endswith('.json'):
            try:
                with open(os.path.join(REPORTS_FOLDER, f), 'r', encoding='utf-8') as fh:
                    data = json.load(fh)
                    reports.append({
                        'id': data.get('id'),
                        'timestamp': data.get('timestamp'),
                        'patient_name': data.get('patient_name', 'Unknown'),
                        'prediction': data.get('prediction'),
                        'confidence': data.get('confidence')
                    })
            except Exception:
                pass
    return jsonify(reports)


@app.route('/api/history/<report_id>', methods=['GET'])
def get_report(report_id):
    """Return a specific saved report."""
    report_path = os.path.join(REPORTS_FOLDER, f'{report_id}.json')
    if not os.path.exists(report_path):
        return jsonify({'error': 'Report not found'}), 404
    with open(report_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return jsonify(data)


@app.route('/api/history/<report_id>', methods=['DELETE'])
def delete_report(report_id):
    """Delete a specific saved report."""
    report_path = os.path.join(REPORTS_FOLDER, f'{report_id}.json')
    if os.path.exists(report_path):
        os.remove(report_path)
        return jsonify({'success': True})
    return jsonify({'error': 'Report not found'}), 404


if __name__ == '__main__':
    app.run(debug=True, port=5000)

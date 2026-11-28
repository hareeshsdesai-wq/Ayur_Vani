import os
import csv
import pandas as pd
from sklearn.model_selection import train_test_split

# Ensure directory exists
os.makedirs("dataset", exist_ok=True)

data = []

# ---- ENGLISH ----
english = [
    "Bowels to be evacuated in the morning before Snehapana.",
    "Take hot water bath.",
    "Snehapana is to be consumed in empty stomach in early morning.",
    "Drink only warm water as required until good hunger is achieved.",
    "Eat the prescribed food as directed by the physician after getting good hunger in the afternoon and night.",
    "Sleep at 10 pm and wake up at 6 am.",
    "No tea, coffee, breakfast, snacks are advised.",
    "Roti, chapati, curry is not to be taken in food.",
    "Avoid drinking cold water, cold drinks.",
    "No fruit juices.",
    "Avoid day sleep.",
    "Wandering in sun-light, wind and cold weather is not preferred.",
    "Excessive walking, jogging, sitting is not advisable.",
    "Traveling is not good during treatment.",
    "Avoid strenuous works.",
    "No night wakening or night duties.",
    "Avoid fan.",
    "Avoid mental strain and stress.",
    "Wake up 5 o'clock in the morning.",
    "Bowels to be evacuated.",
    "Undergo the treatments of Abhyanga, Baspa sweda.",
    "Take breakfast, dahi vada, sweets around 100 gms.",
    "Lunch, payasa, 1 bowl rice, sambar with curds, 1 banana.",
    "Evening sweets about 100 to 150 gms.",
    "Dinner curd rice, 2 bananas.",
    "Drink boiled and cooled water.",
    "Avoid cold water, cold drinks, ice creams, freeze foods.",
    "Avoid spicy foods.",
    "No travelling.",
    "Take treatments Abhyanga and bashpa sweda on empty stomach or after 3 hours of food.",
    "Take pomegranate juice or lemon juice around 1 glass.",
    "Food as prescribed by the physician.",
    "Evacuate bowels before niruha basti.",
    "Take niruha basti in empty stomach.",
    "During the administration of basti be relaxed and take deep breathe.",
    "The medicine if retained in abdomen for 30 minutes will give good therapeutic benefits.",
    "Lie calm and be relaxed for more retention.",
    "Non vegetarian people may take meat soup.",
    "Don't take niruha basti after food.",
    "Don't think of bowel evacuation.",
    "Evacuate bowels in the morning.",
    "Have breakfast or lunch just before anuvasana basti.",
    "Be relaxed and take deep breathe during the administration of basti.",
    "After the administration lie down on the bed for 10 minutes.",
    "Anuvasana basti if retained in abdomen for 6 to 9 hours will give good therapeutic benefits.",
    "Take lunch or dinner at least 3 hours after anuvasana basti.",
    "Food must be light, 2 roti with curry, 1 bowl rice with sambar.",
    "Don't take anuvasana basti in empty stomach.",
    "Avoid ghee, milk, curds, spicy, bakery foods.",
    "Nasya karma is preferred in empty stomach or after 3 hours of lunch.",
    "Breakfast 2 idlis with chutney, upama or pove.",
    "Prefer food in hot form.",
    "Drink warm water.",
    "Hot water bath is advised.",
    "Keep cotton in ears while wandering outside.",
    "Be warm by wearing sweaters.",
    "Curds, buttermilk are not to be taken in meals.",
    "Avoid head bath during nasya karma course.",
    "Don't travel more than 5 km per day.",
]
data += [("english", s) for s in english]

# ---- HINDI ----
hindi = [
    "सुबह स्नेहपान से पहले शौच करके आना चाहिए।",
    "गर्म पानी से नहाएं।",
    "सुबह-सुबह खाली पेट स्नेहन का सेवन करना है।",
    "अच्छी भूख लगने तक जरूरत के अनुसार ही गर्म पानी पिएं।",
    "चिकित्सक के निर्देशानुसार भूख लगने पर भोजन करें।",
    "रात दस बजे सोएं और सुबह छह बजे उठें।",
    "चाय, कॉफी, नाश्ता की अनुमति नहीं दी जाती है।",
    "भोजन में रोटी, चपाती, दाल का सेवन नहीं करना चाहिए।",
    "ठंडा पानी, कोल्ड ड्रिंक पीने से बचें।",
    "फलों का रस नहीं सेवन करना चाहिए।",
    "दिन में सोने से बचें।",
    "धूप, हवा और ठंडे मौसम में घूमना की अनुमति नहीं है।",
    "अत्यधिक चलना, टहलना, बैठना उचित नहीं है।",
    "इलाज के दौरान यात्रा करना ठीक नहीं है।",
    "भारी काम करने से बचें।",
    "कोई रात्रि जागरण या रात की ड्यूटी नहीं करना चाहिए।",
    "पंखे के इस्तेमाल से बचें।",
    "मानसिक तनाव और तनाव से बचें।",
    "मैं सुबह पांच बजे उठता हूं।",
    "अभ्यंग और बाष्पा स्वेद का उपचार खाली पेट करें या भोजन के 3 घंटे बाद।",
    "उबला और ठंडा पानी पिएं।",
    "अनार का रस या नींबू का रस लगभग 1 गिलास लें।",
    "चिकित्सक द्वारा निर्धारित भोजन।",
    "निरुहा बस्ती से पहले आंतों को खाली कर दें।",
    "खाली पेट निरुहा बस्ती का सेवन करें।",
    "बस्ती के प्रशासन के दौरान आराम से रहें और गहरी सांस लें।",
    "मसालेदार, बेकरी फूड से बचें।",
    "सुबह मल त्याग करें।",
    "अनुवासन बस्ती से ठीक पहले नाश्ता या दोपहर का भोजन करें।",
    "आराम से रहें और बस्ती के प्रशासन के दौरान गहरी सांस लें।",
    "अनुवासन बस्ती को खाली पेट न लें।",
    "घी, दूध, दही, मसालेदार, बेकरी फूड से परहेज करें।",
    "नस्य कर्म को खाली पेट या दोपहर के भोजन के 3 घंटे के बाद प्राथमिकता दी जाती है।",
    "नाश्ता 2 इडली चटनी, उपमा या पोहे के साथ।",
    "भोजन को गर्म रूप में प्राथमिकता दें।",
    "गर्म पानी से नहाने की सलाह दी जाती है।",
    "बाहर घूमते समय कानों में रुई रखें।",
    "स्वेटर पहनकर गर्म रहें।",
    "भोजन में दही, छाछ का सेवन नहीं करना चाहिए।",
    "5 किमी प्रति दिन से अधिक की यात्रा न करें।",
]
data += [("hindi", s) for s in hindi]

# ---- KANNADA ----
kannada = [
    "ಬೆಳಗ್ಗೆ ಎದ್ದ ನಂತರ, ಸ್ನೇಹಪಾನ ವಿಧಿಗೆ ಮುಂಚಿತವಾಗಿ ಮಲವನ್ನು ವಿಸರ್ಜಿಸಿ, ನಿತ್ಯ ಶೌಚವನ್ನು ಮುಗಿಸಿರಿ.",
    "ಬಿಸಿ ನೀರಿನಿಂದ ಸ್ನಾನ ಮಾಡಿ.",
    "ಮುಂಜಾನೆ, ಖಾಲಿ ಹೊಟ್ಟೆಯಲ್ಲಿ ಸ್ನೇಹಪಾನವನ್ನು ಮಾಡಬೇಕು.",
    "ಚೆನ್ನಾಗಿ ಹಸಿವಾಗುವವರೆಗೆ, ಸ್ವಲ್ಪ ಸ್ವಲ್ಪವಾಗಿ ಬಿಸಿ ನೀರನ್ನು ಕುಡಿಯಿರಿ.",
    "ಚೆನ್ನಾಗಿ ಹಸಿವೆಯಾದಾಗ, ವೈದ್ಯರು ಸೂಚಿಸಿದಂತೆ ಆಹಾರವನ್ನು ತೆಗೆದುಕೊಳ್ಳಿ.",
    "ರಾತ್ರಿ ಹತ್ತು ಗಂಟೆಯೊಳಗೆ ಮಲಗಿರಿ ಮತ್ತು ಮುಂಜಾನೆ ಆರು ಗಂಟೆಗೆ ಎದ್ದೇಳಿ.",
    "ಟೀ, ಕಾಫಿ, ಬೆಳಗಿನ ತಿಂಡಿ ಹಾಗೂ ಕುರುಕಲು ತಿನಿಸುಗಳನ್ನು ಸೇವಿಸಬಾರದು.",
    "ರೊಟ್ಟಿ, ಚಪಾತಿ, ಪಲ್ಯಗಳನ್ನು ಆಹಾರದಲ್ಲಿ ತೆಗೆದುಕೊಳ್ಳಬೇಡಿ.",
    "ತಂಪು ಪಾನೀಯ ಮತ್ತು ಇತರ ತಂಪು ಪದಾರ್ಥಗಳನ್ನು ಸೇವಿಸಬೇಡಿ.",
    "ಹಣ್ಣಿನ ರಸಗಳ ಸೇವನೆ ಮಾಡಬೇಡಿ.",
    "ಹಗಲಿನ ಹೊತ್ತು ನಿದ್ರಿಸಬೇಡಿ.",
    "ಅತಿ ಹೆಚ್ಚು ಓಡಾಟ ಮತ್ತು ಒಂದೇ ಸಮನೆ ಕುಳಿತುಕೊಳ್ಳುವುದನ್ನು ಮಾಡಬಾರದು.",
    "ಚಿಕಿತ್ಸೆಯ ವೇಳೆ ಯಾವುದೇ ಪ್ರಯಾಣ ಕೈಗೊಳ್ಳಬೇಡಿ.",
    "ಪರಿಶ್ರಮದ ಕೆಲಸಗಳನ್ನು ಮಾಡಬೇಡಿ.",
    "ರಾತ್ರಿಯ ವೇಳೆ ಎಚ್ಚರವಿರುವುದು ಅಥವಾ ಕೆಲಸ ಮಾಡುವುದು ನಿಷಿದ್ಧ.",
    "ಫ್ಯಾನಿನ ಅಡಿಯಲ್ಲಿ ಮಲಗಬೇಡಿ ಮತ್ತು ಎಸಿ ಬಳಸಬೇಡಿ.",
    "ಮುಂಜಾನೆ ಐದು ಗಂಟೆಗೆ ಎದ್ದೇಳಿ.",
    "ಮಲವನ್ನು ವಿಸರ್ಜಿಸಿ.",
    "ಅಭ್ಯಂಜನ ಮತ್ತು ಹಬೆಯ ಸ್ನಾನದ ಕ್ರಿಯೆಗಳನ್ನು ಮಾಡಿಸಿಕೊಳ್ಳಿ.",
    "ಕಾದಾರಿದ ನೀರನ್ನು ಕುಡಿಯಿರಿ.",
    "ತಣ್ಣನೆಯ ನೀರು, ಐಸ್ ಕ್ರೀಮ್, ತಂಪು ಪಾನೀಯ ಸೇವಿಸಬಾರದು.",
    "ಮಸಾಲೆ ಪದಾರ್ಥಗಳನ್ನು ಸೇವಿಸಬೇಡಿ.",
    "ದಾಳಿಂಬೆಯ ರಸವನ್ನು ಅಥವಾ ನಿಂಬೆಯ ರಸ ಪಾನಕವನ್ನು ಸುಮಾರು ಒಂದು ಲೋಟದಷ್ಟು ಸೇವಿಸಿರಿ.",
    "ನಿಮ್ಮ ಊಟ ವೈದ್ಯರ ಸಲಹೆ ಸೂಚನೆಗಳಿಗೆ ಅನುಸಾರವಾಗಿರಲಿ.",
    "ಮುಂಜಾನೆಯ ನಿತ್ಯ ಶೌಚವನ್ನು ಮುಗಿಸಿರಿ.",
    "ಬಸ್ತಿ ಪಡೆಯುವಾಗ ಆರಾಮವಾಗಿ ಮಲಗಿ, ದೀರ್ಘ ಶ್ವಾಸಗಳನ್ನು ತೆಗೆದುಕೊಳ್ಳುತ್ತಾ ಉಸಿರಾಡಿ.",
    "ಬಸ್ತಿ ಪಡೆದ ನಂತರ, ಹತ್ತು ನಿಮಿಷಗಳ ಕಾಲ ಹಾಸಿಗೆಯಲ್ಲಿ ಮಲಗಿರಿ.",
    "ಖಾಲಿ ಹೊಟ್ಟೆಯಲ್ಲಿ ಬಸ್ತಿ ಪಡೆಯಬೇಡಿ.",
    "ಹಾಲು, ತುಪ್ಪ, ಮೊಸರು, ಖಾರದ ಪದಾರ್ಥ ಮತ್ತು ಬೇಕರಿಯ ತಿನಿಸುಗಳನ್ನು ಸೇವಿಸಬಾರದು.",
    "ನಸ್ಯ ಕರ್ಮವನ್ನು ಖಾಲಿ ಹೊಟ್ಟೆಯಲ್ಲಿ ಅಥವಾ ಊಟವಾದ ಮೂರು ಗಂಟೆಗಳ ನಂತರ ಮಾಡಿಸಿಕೊಳ್ಳಬೇಕು.",
    "ಬಿಸಿ ನೀರಿನಿಂದ ಸ್ನಾನ ಮಾಡಿ.",
    "ಹೊರಗೆ ಹೋಗುವ ಸಂದರ್ಭ ಬಂದಲ್ಲಿ, ಕಿವಿಯನ್ನು ಸರಿಯಾಗಿ ಮುಚ್ಚುವಂತೆ ಉಣ್ಣೆಯನ್ನು ಧರಿಸಿರಿ.",
    "ಸ್ವೆಟರ್ ಗಳನ್ನು ಧರಿಸಿ ಬೆಚ್ಚಗಿರಿ.",
    "ಮೊಸರು-ಮಜ್ಜಿಗೆಯನ್ನು ಸೇವಿಸಬೇಡಿ.",
    "ದಿನಕ್ಕೆ ಐದು ಕಿಲೋಮೀಟರ್ ಗಿಂತಲೂ ಹೆಚ್ಚಿನ ಪ್ರಯಾಣವನ್ನು ಕೈಗೊಳ್ಳಬೇಡಿ.",
]
data += [("kannada", s) for s in kannada]

# ---- MARATHI ----
marathi = [
    "सकाळी शौचास जाऊन यावे.",
    "गरम पाण्याने आंघोळ करा.",
    "स्नेहपानाचे सेवन सकाळी रिकाम्या पोटी करावे.",
    "चांगली भूक लागेपर्यंत आवश्यकतेनुसार फक्त गरम पाणी प्या.",
    "दुपारी आणि रात्री चांगली भूक लागल्यानंतर डॉक्टरांनी सांगितल्याप्रमाणे अन्न खावे.",
    "रात्री दहा वाजता झोपावे आणि सकाळी सहा वाजता उठावे.",
    "चहा, कॉफी, नाश्ता, स्नॅक्स टाळा.",
    "रोटी, चपाती, भाजी हे जेवणात घेऊ नये.",
    "थंड पाणी, थंड पेय पिणे टाळा.",
    "फळांचा रस पिणे टाळा.",
    "दिवसाची झोप टाळा.",
    "ऊन, वारा आणि थंड हवामानात भटकणे टाळा.",
    "जास्त चालणे, धावणे, बसणे योग्य नाही.",
    "उपचारादरम्यान प्रवास करणे चांगले नाही.",
    "कठोर कामे टाळा.",
    "रात्रीचे जागरण टाळा.",
    "पंखा टाळा.",
    "मानसिक ताण आणि तणाव टाळा.",
    "सकाळी पाच वाजता उठावे.",
    "अभ्यंग व बाष्प स्वेद करावे.",
    "नाश्ता करावा, दहि वडा, गोड पदार्थ 100 ग्रॅम.",
    "जेवणात खीर, 1 वाटी भात, सांभार, दहि, 1 केळ खावे.",
    "उकळून थंड केलेले पाणी प्यावे.",
    "लिंबाचे सरबत किंवा डाळिंबाचा रस 1 ग्लास प्यावा.",
    "वैद्यांनी सांगितल्याप्रमाणे आहार घ्यावा.",
    "अनुवासन बस्ती सहा ते नऊ तास पोटात रोखून धरल्यास चांगला फायदा होतो.",
    "आधी नाश्ता किंवा जेवण करावे.",
    "आरामात, दीर्घ श्वास घ्या.",
    "बस्ती दिल्यानंतर दहा मिनिटे आडवे झोपा.",
    "रिकाम्या पोटी अनुवासन बस्ती घेऊ नका.",
    "तूप, दूध, दही, मसालेदार, बेकरी पदार्थ टाळा.",
    "नस्य कर्म हे उपाशीपोटी किंवा जेवल्यानंतर तीन तासाने केले जाते.",
    "नाश्ता दोन इडली, चटणी, उपमा किंवा पोहे.",
    "गरम जेवण च जेवावे.",
    "गरम पाण्याने आंघोळ करावी.",
    "बाहेर फिरताना कानात कापसाचा बोळा घालावा.",
    "स्वेटर घालावे.",
    "दही, ताक इत्यादी चा जेवणात समावेश करु नये.",
    "पाच किलोमीटर प्रती दिन अधिक प्रवास टाळावा.",
]
data += [("marathi", s) for s in marathi]

# Save full data
df = pd.DataFrame(data, columns=["language", "text"]).drop_duplicates(subset="text")
df.to_csv("dataset/langid_full_data.csv", index=False)
print(f"Total sentences: {len(df)}")
print(df.language.value_counts())

# 80/20 train/test split
langs = ["english", "hindi", "kannada", "marathi"]
df["y"] = df.language.map({l: i for i, l in enumerate(langs)})
train_df, test_df = train_test_split(df, test_size=0.2, stratify=df.y, random_state=0)

train_df.to_csv("dataset/train_final.csv", index=False)
test_df.to_csv("dataset/test_final.csv", index=False)
print(f"Saved: dataset/train_final.csv ({len(train_df)} rows)")
print(f"Saved: dataset/test_final.csv ({len(test_df)} rows)")
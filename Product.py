from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import joblib
import pandas as pd
import spacy
import nltk
import re
import subprocess
import sys

#


def install(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])


required_packages = ["pandas", "scikit-learn", "nltk", "spacy", "joblib"]

for pkg in required_packages:
    try:
        __import__(pkg)
    except ImportError:
        install(pkg)

# import libraries


nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
try:
    nlp = spacy.load("en_core_web_sm")

except:
    subprocess.check_call(
        [sys.executable, "-m", "spacy", "download", "en_core_web_sm"])

# review dataset
texts = ["""I'm writing this review 9 months after use. I'd give this frying pan no starts if I could. Month 2: The 12-inch frying pan became oddly warped and began to wobble on the burner. Month 5: The handle became really loose and felt like it was hanging on by a thread and the wobble became worse. Month 9: Eggs and other food stated sliding to one side of the pan and cooking things unevenly. The wobbling became ridiculous. Do yourself a favor and don't make the same mistake I did. I tried saving a few bucks but ended up with this God-forsaken pan that didn't even last a year. I just bought the OXO Good Grips 12-inch frying pan for only $8 more, and believe me, I could tell right way it is a lot better quality and far more. superior to this hunk of junk they call a frying pan. You get what you pay for.""", """I LOVE these. Awesome. I can easily hear something up and it never sticks to the pan. Beautiful, beautiful, set of pans. Really love these. Cooks everything beautifully. Nothing sticks! I can finally make omelettes without them sticking to the pan! I highly recommend these. All 3 sizes that are in the set are just what I wanted.""", """They're perfect, as long as you follow the directions for the products they'll perform beautifully.""",
         """Okay, I ordered two frying pans; this one (Circulon A1) and a Faberware Induction Frying Pan. Both in the 12 inch variants. The first test I always run is to verify they are actually induction! Yes, I've bought pans in the past that said they were induction, but weren't! So a mug of water in each, turning up the element to boost. Both of the pans passed the first test handsomely. Neither is expensive but the Faberware is almost half the price of the Circulon. However, the Circulon is much better at distributing heat from the induction element. On an 8 inch element, the boil pattern quickly covered most of the base, whereas with the Faberware you get near-instant heat but the boil pattern matches to the induction coils. In other words, for most uses the Circulon is clearly the better frying/saute pan. The second test is to look for doming of the frying pan in normal usage because I need to do this to confirm if it was a good product. The Circulon was decent - a small amount of doming but keep in mind I was running it at 5000W for about 5 minutes, and it regained its shape on cooling. I have not tried this on the Faberware because, from experience, I know this test can damage pans with poor or mediocre heat distribution. The handle of the Circulon is rubber - whether it proves durable, only time will tell. Likewise the quality of the non-stick surface. I'll report back in a few months on it's non-stick properties and endurance. The Faberware has an all metal handle which remains cool in normal usage. Of the two, the Faberware is the one to stick in the oven. The Faberware obviously lacks the heat distribution qualities of the Circulon, but to be fair it's a lighter pan, which may suit people more used to aluminum-only pans, or perhaps older people who would struggle with a heavy pan. Both of these frying pans together weigh less than my 12 inch Demeyere saute pan but we're talking a whole other price bracket. I cook every day, everything from classic French to Indonesian, Turkish to Moroccan, Malaysian to VIetnamese. So these pans get a workout. No induction pan I've tried, at any price point, is suitable for wok cooking (I have a water cooled wok burner for that). However, that aside, the Circulon A1 has handled everything I've needed it to do. So on average I expect a cheap frying pan to last around one year, maybe two. That's what I expect from these pans, but I'll report back if they fail to make the grade. Of the two, however, the Circulon is my clear favorite. I have bought expensive frying pans in the past, at exorbitant prices, but the non-stick failed regardless. I don't like getting black chips of non-stick in my food. Overall, it's my experience that buying cheap(ish) induction pans makes sense from a purely financial perspective, but obviously that is somewhat subjective.""", """Terrible warping as soon as they heat up! These pans are horrible! If you like even heat over the surface area of your sauté pan, DO NOT BUY THESE! As soon as the pan gets hot, it warps to the point that only a very small part of the pan is the ONLY part that is in contact with the burner! So only the food in the very center of the pan cooks while everything else in the pan doesn’t cook because there is no contact to the burner. Please spend the extra money on a better quality sauté pan set! I had to immediately buy a whole new set due to this one not doing the one thing it was meant to do! Cook my food! I added a video of how bad the pan is warped while trying to sear a corned beef brisket. You can see how it spins freely and wobbles due to the fact that the only part of the pan still touching the burner is a very small area in the center.""", """See pics. I got these about 2 weeks ago and loved the nonstick quality but started noticing scratches on my glass top stove on the burner I use the most. I couldn't figure out what was happening until this morning when I used a different burner. Once I finished cooking I pick up the pan to put it in the sink and that was my aha moment! Now that burner had the same scratches. It would probably be OK on a regular stove but if you have a glass top I would not buy these. Now I have to send them back but unfortunately the damage to my stove is already done. There should have been a warning not to use on glass top stoves.""", """I had previously purchased a set of these Amazon Basics non-stick pan and was pleased with them. I understood that at the price point, these were not going to be a top of the line pan so it didn't concern me when I had to replace them after two years. However, the new set that Amazon is selling under their "Basics" brand is far inferior to the original ones. The metal is much thinner and easily warped and the non-stick surface starting flaking off after just 2 months."""]

labels = ["negative", "positive", "positive",
          "positive", "negative", "negative", "negative"]

# Create DataFrame
df = pd.DataFrame({
    "text": texts,
    "label": labels
})

print("Class Distribution:\n", df['label'].value_counts())

df['length'] = df['text'].apply(lambda x: len(x.split()))
print("\nText Length Stats:\n", df['length'].describe())

print("\nMissing Values:\n", df.isnull().sum())

# Preprocessing
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()


def preprocess_review(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)

    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    tokens = [word for word in tokens if len(word) > 2]

    return " ".join(tokens)


# Apply preprocessing
df['clean_text'] = df['text'].apply(preprocess_review)

print("\nSample Cleaned Text:\n", df['clean_text'].iloc[0][:200])

# train-test split
X = df['clean_text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42
)

# TF-IDF
vectorizer = TfidfVectorizer(max_features=1000)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Model and training
model = LogisticRegression(max_iter=1000)

model.fit(X_train_vec, y_train)

# Evaluation
y_pred = model.predict(X_test_vec)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Model saving
joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("\nModel and vectorizer saved successfully!")

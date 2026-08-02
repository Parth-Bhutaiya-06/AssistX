import json
import random
import re
import string
from pathlib import Path

import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ------------------------------------------------------------
# Download Required NLTK Resources
# ------------------------------------------------------------

NLTK_PACKAGES = [
    "punkt",
    "punkt_tab",
    "stopwords",
    "wordnet",
    "omw-1.4",
]


def download_nltk_resources():
    """
    Download required NLTK resources only if they
    are not already installed.
    """

    for package in NLTK_PACKAGES:
        try:
            nltk.data.find(package)
        except LookupError:
            nltk.download(package, quiet=True)


download_nltk_resources()


# ------------------------------------------------------------
# NLP Preprocessing Class
# ------------------------------------------------------------

class TextPreprocessor:

    def __init__(self):

        self.lemmatizer = WordNetLemmatizer()
        

        self.stop_words = set(stopwords.words("english"))

    def clean_text(self, text: str) -> str:
        """
        Basic text cleaning.
        """

        text = text.lower()

        text = re.sub(r"http\S+", "", text)

        text = re.sub(r"www\S+", "", text)

        text = re.sub(r"\S+@\S+", "", text)

        text = re.sub(r"\d+", " ", text)

        text = text.translate(
            str.maketrans("", "", string.punctuation)
        )

        text = re.sub(r"\s+", " ", text).strip()

        return text

    def tokenize(self, text: str):
        """
        Tokenize sentence.
        """

        return word_tokenize(text)

    def remove_stopwords(self, tokens):
        """
        Remove stop words.
        """

        return [
            word
            for word in tokens
            if word not in self.stop_words
        ]

    def lemmatize(self, tokens):
        """
        Lemmatize words.
        """

        return [
            self.lemmatizer.lemmatize(word)
            for word in tokens
        ]

    def preprocess(self, text: str) -> str:
        """
        Full preprocessing pipeline.
        """

        text = self.clean_text(text)

        tokens = self.tokenize(text)

        tokens = self.remove_stopwords(tokens)

        tokens = self.lemmatize(tokens)

        return " ".join(tokens)


# ------------------------------------------------------------
# Utility Functions
# ------------------------------------------------------------

def load_intents(file_path="intents.json"):
    """
    Load intents from JSON file.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Knowledge base not found: {file_path}"
        )

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def flatten_intents(data):
    """
    Convert intents into training dataset.

    Returns
    -------
    sentences
    labels
    responses
    """

    sentences = []

    labels = []

    responses = {}

    for intent in data["intents"]:

        tag = intent["tag"]

        responses[tag] = intent["responses"]

        for pattern in intent["patterns"]:

            sentences.append(pattern)

            labels.append(tag)

    return sentences, labels, responses


def cosine_confidence(score: float) -> float:
    """
    Convert cosine similarity
    into percentage.
    """

    score = max(0.0, min(score, 1.0))

    return round(score * 100, 2)


def choose_response(response_list):
    """
    Pick random response.
    """

    return random.choice(response_list)


def print_banner():
    """
    Console banner.
    """

    print()

    print("=" * 60)

    print("      NLP CUSTOMER SUPPORT CHATBOT")

    print("=" * 60)

    print()


# ------------------------------------------------------------
# Global Objects
# ------------------------------------------------------------

preprocessor = TextPreprocessor()

# ------------------------------------------------------------
# ChatBot NLP Engine
# ------------------------------------------------------------

class ChatBot:

    def __init__(
        self,
        intents_file: str = "intents.json",
        confidence_threshold: float = 0.30
    ):
        """
        Initialize the NLP chatbot.
        """

        self.intents_file = intents_file

        self.confidence_threshold = confidence_threshold

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            lowercase=False,
            sublinear_tf=True,
            max_features=5000
        )

        self.training_sentences = []

        self.training_labels = []

        self.training_vectors = None

        self.responses = {}

        self.intent_data = {}

        self.total_patterns = 0

        self.total_intents = 0

        self.model_ready = False

        self.load_and_train()

    # --------------------------------------------------------

    def load_and_train(self):
        """
        Load the knowledge base and train
        the TF-IDF model.
        """

        print_banner()

        print("Loading knowledge base...")

        self.intent_data = load_intents(
            self.intents_file
        )

        (
            sentences,
            labels,
            responses
        ) = flatten_intents(
            self.intent_data
        )

        print(f"Found {len(labels)} training patterns")

        processed_sentences = []

        print("Preprocessing sentences...")

        for sentence in sentences:

            processed = preprocessor.preprocess(
                sentence
            )

            processed_sentences.append(processed)

        print("Training TF-IDF model...")

        self.training_vectors = (
            self.vectorizer.fit_transform(
                processed_sentences
            )
        )

        self.training_sentences = processed_sentences

        self.training_labels = labels

        self.responses = responses

        self.total_patterns = len(
            processed_sentences
        )

        self.total_intents = len(
            responses
        )

        self.model_ready = True

        print("Training completed successfully.")

        print()

        print(f"Intents : {self.total_intents}")

        print(f"Patterns: {self.total_patterns}")

        print()

    # --------------------------------------------------------

    def reload(self):
        """
        Reload intents and retrain.
        """

        print()

        print("Reloading chatbot...")

        self.load_and_train()

    # --------------------------------------------------------

    def is_ready(self):
        """
        Returns True if model is trained.
        """

        return self.model_ready

    # --------------------------------------------------------

    def statistics(self):
        """
        Return chatbot statistics.
        """

        return {

            "total_intents": self.total_intents,

            "total_patterns": self.total_patterns,

            "vector_features":
                len(
                    self.vectorizer.get_feature_names_out()
                ),

            "confidence_threshold":
                self.confidence_threshold,

            "model_ready":
                self.model_ready

        }

    # --------------------------------------------------------

    def list_intents(self):
        """
        Return available intent names.
        """

        return list(
            self.responses.keys()
        )

    # --------------------------------------------------------

    def has_intent(
        self,
        intent_name: str
    ):
        """
        Check whether an intent exists.
        """

        return intent_name in self.responses

    # --------------------------------------------------------

    def get_random_response(
        self,
        intent_name: str
    ):
        """
        Return random response
        for an intent.
        """

        if not self.has_intent(intent_name):

            return None

        return choose_response(
            self.responses[intent_name]
        )

    # --------------------------------------------------------

    def add_intent(
        self,
        tag,
        patterns,
        responses
    ):
        """
        Add a new intent dynamically.

        Note:
        Changes remain in memory only.
        """

        self.responses[tag] = responses

        self.intent_data["intents"].append(

            {
                "tag": tag,
                "patterns": patterns,
                "responses": responses
            }

        )

    # --------------------------------------------------------

    def save_knowledge_base(self):
        """
        Save updated knowledge base
        back to JSON.
        """

        with open(
            self.intents_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(

                self.intent_data,

                file,

                indent=4,

                ensure_ascii=False

            )

    # --------------------------------------------------------

    def retrain(self):
        """
        Save and retrain model.
        """

        self.save_knowledge_base()

        self.reload()
        
    # --------------------------------------------------------

    def predict(self, user_message: str):
        """
        Predict the best matching intent for a user message.

        Returns
        -------
        dict
        """

        if not self.model_ready:

            raise RuntimeError(
                "ChatBot model has not been trained."
            )

        if not user_message.strip():

            return {

                "success": False,

                "intent": "fallback",

                "response": self.get_random_response(
                    "fallback"
                ),

                "confidence": 0.0,

                "matched_pattern": None

            }

        processed = preprocessor.preprocess(
            user_message
        )

        user_vector = self.vectorizer.transform(
            [processed]
        )

        similarity_scores = cosine_similarity(

            user_vector,

            self.training_vectors

        )[0]

        best_index = int(
            np.argmax(similarity_scores)
        )

        best_score = float(
            similarity_scores[best_index]
        )

        confidence = cosine_confidence(
            best_score
        )

        if best_score < self.confidence_threshold:

            return {

                "success": False,

                "intent": "fallback",

                "response": self.get_random_response(
                    "fallback"
                ),

                "confidence": confidence,

                "matched_pattern": None

            }

        intent = self.training_labels[
            best_index
        ]

        response = self.get_random_response(
            intent
        )

        return {

            "success": True,

            "intent": intent,

            "response": response,

            "confidence": confidence,

            "matched_pattern":
                self.training_sentences[
                    best_index
                ]

        }

    # --------------------------------------------------------

    def get_response(self, message: str):
        """
        Return only chatbot response.
        """

        result = self.predict(message)

        return result["response"]

    # --------------------------------------------------------

    def predict_top_k(
        self,
        message: str,
        top_k: int = 5
    ):
        """
        Return Top-K matching intents.
        Useful for debugging.
        """

        processed = preprocessor.preprocess(
            message
        )

        vector = self.vectorizer.transform(
            [processed]
        )

        scores = cosine_similarity(

            vector,

            self.training_vectors

        )[0]

        indices = np.argsort(
            scores
        )[::-1][:top_k]

        predictions = []

        for index in indices:

            predictions.append(

                {

                    "intent":
                        self.training_labels[index],

                    "pattern":
                        self.training_sentences[index],

                    "confidence":
                        cosine_confidence(
                            scores[index]
                        )

                }

            )

        return predictions

    # --------------------------------------------------------

    def debug(self, message: str):
        """
        Print prediction details.
        """

        result = self.predict(message)

        print()

        print("-" * 60)

        print("User Message")

        print(message)

        print()

        print("Detected Intent")

        print(result["intent"])

        print()

        print("Confidence")

        print(result["confidence"])

        print("%")

        print()

        print("Matched Pattern")

        print(result["matched_pattern"])

        print()

        print("Bot Response")

        print(result["response"])

        print("-" * 60)

        print()

    # --------------------------------------------------------

    def chat(self):
        """
        Terminal chat mode.
        """

        print()

        print("ChatBot is Ready.")

        print("Type 'exit' to quit.")

        print()

        while True:

            user_input = input("You : ")

            if user_input.lower() in [

                "exit",

                "quit",

                "bye"

            ]:

                print()

                print("Bot :", self.get_response(
                    "bye"
                ))

                break

            result = self.predict(
                user_input
            )

            print()

            print(
                "Bot :",
                result["response"]
            )

            print(
                f"(Confidence: {result['confidence']}%)"
            )

            print()

import logging
from logging.handlers import RotatingFileHandler
from datetime import datetime


# ------------------------------------------------------------
# Logging Configuration
# ------------------------------------------------------------

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

logger = logging.getLogger("CustomerSupportBot")
logger.setLevel(logging.INFO)

if not logger.handlers:

    file_handler = RotatingFileHandler(
        LOG_DIR / "chatbot.log",
        maxBytes=1024 * 1024,
        backupCount=5,
        encoding="utf-8"
    )

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)


# ------------------------------------------------------------
# Helper Functions
# ------------------------------------------------------------

def log_chat(user_message, bot_response, confidence):

    logger.info(

        f"USER='{user_message}' | "

        f"BOT='{bot_response}' | "

        f"CONFIDENCE={confidence}"

    )


def chatbot_information(bot):

    return {

        "Bot Name": "Customer Support Bot",

        "Version": "1.0.0",

        "Framework": "Flask",

        "NLP Engine": "TF-IDF + Cosine Similarity",

        "Total Intents": bot.total_intents,

        "Training Patterns": bot.total_patterns,

        "Vocabulary Size":
            len(bot.vectorizer.get_feature_names_out()),

        "Confidence Threshold":
            bot.confidence_threshold,

        "Model Ready":
            bot.model_ready

    }


def print_information(bot):

    info = chatbot_information(bot)

    print()

    print("=" * 60)

    print("CHATBOT INFORMATION")

    print("=" * 60)

    for key, value in info.items():

        print(f"{key:<25}: {value}")

    print()


# ------------------------------------------------------------
# Interactive Console
# ------------------------------------------------------------

def start_console_chat():

    bot = ChatBot()

    print_information(bot)

    print("Customer Support Bot Started")

    print("Type 'exit' to quit")

    print()

    while True:

        message = input("You : ").strip()

        if not message:

            continue

        if message.lower() in [

            "exit",

            "quit",

            "bye"

        ]:

            print()

            print("Bot :", bot.get_response("bye"))

            break

        result = bot.predict(message)

        log_chat(

            message,

            result["response"],

            result["confidence"]

        )

        print()

        print("Bot :", result["response"])

        print(

            f"Intent      : {result['intent']}"

        )

        print(

            f"Confidence  : {result['confidence']}%"

        )

        print()


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

if __name__ == "__main__":

    start_console_chat()


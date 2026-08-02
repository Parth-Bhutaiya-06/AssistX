import logging
from datetime import datetime

from flask import (
    Flask,
    render_template,
    request,
    jsonify
)

from chatbot import (
    ChatBot,
    log_chat,
    chatbot_information
)


# ------------------------------------------------------------
# Flask Configuration
# ------------------------------------------------------------

app = Flask(__name__)

app.config["JSON_SORT_KEYS"] = False


# ------------------------------------------------------------
# Logging
# ------------------------------------------------------------

logger = logging.getLogger(
    "CustomerSupportBot"
)


# ------------------------------------------------------------
# Initialize NLP Chatbot
# ------------------------------------------------------------

print("Initializing Customer Support AI...")

bot = ChatBot(
    intents_file="intents.json",
    confidence_threshold=0.30
)

print("Chatbot Ready")


# ------------------------------------------------------------
# Home Page
# ------------------------------------------------------------

@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# ------------------------------------------------------------
# Chat API
# ------------------------------------------------------------

@app.route(
    "/chat",
    methods=["POST"]
)
def chat():

    try:

        data = request.get_json()

        if not data:

            return jsonify({

                "success": False,

                "message":
                    "Invalid request"

            }), 400


        user_message = data.get(
            "message",
            ""
        ).strip()


        if not user_message:

            return jsonify({

                "success": False,

                "message":
                    "Message cannot be empty"

            }), 400


        result = bot.predict(
            user_message
        )


        log_chat(

            user_message,

            result["response"],

            result["confidence"]

        )


        return jsonify({

            "success": True,

            "data": {

                "message":
                    result["response"],

                "intent":
                    result["intent"],

                "confidence":
                    result["confidence"],

                "timestamp":
                    datetime.now()
                    .strftime(
                        "%Y-%m-%d %H:%M:%S"
                    )

            }

        })


    except Exception as error:


        logger.exception(
            "Chat API Error"
        )


        return jsonify({

            "success": False,

            "message":
                "Something went wrong. Please try again."

        }), 500



# ------------------------------------------------------------
# Chatbot Status API
# ------------------------------------------------------------

@app.route(
    "/status",
    methods=["GET"]
)
def status():


    return jsonify({

        "success": True,

        "status":
            "online",

        "chatbot":
            chatbot_information(bot),

        "time":
            datetime.now()
            .strftime(
                "%Y-%m-%d %H:%M:%S"
            )

    })


# ------------------------------------------------------------
# Reload Knowledge Base
# ------------------------------------------------------------

@app.route(
    "/reload",
    methods=["POST"]
)
def reload_bot():

    try:

        bot.reload()


        return jsonify({

            "success": True,

            "message":
                "Knowledge base reloaded"

        })


    except Exception as error:


        logger.exception(
            "Reload Error"
        )


        return jsonify({

            "success": False,

            "message":
                str(error)

        }), 500



# ------------------------------------------------------------
# Error Handlers
# ------------------------------------------------------------

@app.errorhandler(404)
def page_not_found(error):

    return jsonify({

        "success": False,

        "message":
            "Page not found"

    }), 404



@app.errorhandler(500)
def server_error(error):

    return jsonify({

        "success": False,

        "message":
            "Internal server error"

    }), 500



# ------------------------------------------------------------
# Run Application
# ------------------------------------------------------------

if __name__ == "__main__":

    app.run(

        host="0.0.0.0",

        port=5000,

        debug=True

    )
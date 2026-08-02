/* ------------------------------------------------------------
   Customer Support AI - Frontend Controller
------------------------------------------------------------ */


document.addEventListener(
    "DOMContentLoaded",
    () => {


        const chatBox =
            document.getElementById(
                "chatBox"
            );


        const userInput =
            document.getElementById(
                "userInput"
            );


        const sendButton =
            document.getElementById(
                "sendButton"
            );


        const typing =
            document.getElementById(
                "typing"
            );



        /*
            Initialize chatbot
        */

        console.log(
            "Customer Support AI Loaded"
        );



        /*
            Send button click
        */


        sendButton.addEventListener(
            "click",
            sendMessage
        );



        /*
            Enter key support
        */


        userInput.addEventListener(
            "keypress",
            function(event){


                if(
                    event.key === "Enter"
                ){

                    sendMessage();

                }


            }
        );




        /*
            Main send message function
        */


        async function sendMessage(){


            const message =
                userInput.value.trim();



            if(
                message === ""
            ){

                return;

            }



            addMessage(

                message,

                "user"

            );



            userInput.value = "";



            showTyping();



            try {


                const response =
                    await fetch(
                        "/chat",
                        {

                            method:"POST",

                            headers:{

                                "Content-Type":
                                "application/json"

                            },


                            body:
                                JSON.stringify({

                                    message:
                                    message

                                })

                        }
                    );



                const data =
                    await response.json();




                hideTyping();



                if(
                    data.success
                ){


                    addMessage(

                        data.data.message,

                        "bot",

                        data.data.confidence

                    );


                }

                else{


                    addMessage(

                        "Sorry, something went wrong.",

                        "bot"

                    );


                }



            }


            catch(error){


                console.error(
                    "Chat Error:",
                    error
                );


                hideTyping();



                addMessage(

                    "Unable to connect to server. Please try again.",

                    "bot"

                );


            }



        }




        /*
            Create message bubble
        */


        function addMessage(
            message,
            sender,
            confidence=null
        ){


            const messageDiv =
                document.createElement(
                    "div"
                );



            messageDiv.className =
                `message ${
                    sender === "user"
                    ?
                    "user-message"
                    :
                    "bot-message"
                }`;



            const avatar =
                sender === "user"
                ?
                "👤"
                :
                "🤖";




            let confidenceText = "";



            if(
                confidence
            ){

                confidenceText =
                `<small>
                    Confidence: ${confidence}%
                </small>`;

            }



            messageDiv.innerHTML = `


                <div class="avatar">

                    ${avatar}

                </div>



                <div class="message-content">


                    <p>
                        ${escapeHTML(message)}
                    </p>


                    ${confidenceText}


                    <span class="time">

                        ${getTime()}

                    </span>


                </div>


            `;



            chatBox.appendChild(

                messageDiv

            );



            scrollBottom();


        }





        /*
            Typing animation
        */


        function showTyping(){


            typing.style.display =
                "flex";


        }




        function hideTyping(){


            typing.style.display =
                "none";


        }





        /*
            Auto scroll
        */


        function scrollBottom(){


            chatBox.scrollTop =
                chatBox.scrollHeight;


        }





        /*
            Current time
        */


        function getTime(){


            const now =
                new Date();



            return now.toLocaleTimeString(
                [],
                {

                    hour:"2-digit",

                    minute:"2-digit"

                }
            );


        }





        /*
            Security:
            Prevent HTML injection
        */


        function escapeHTML(
            text
        ){


            const div =
                document.createElement(
                    "div"
                );


            div.textContent =
                text;


            return div.innerHTML;


        }




    }
);
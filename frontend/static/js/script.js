document.addEventListener("DOMContentLoaded", () => {

    const form = document.getElementById("animalForm");
    const loading = document.getElementById("loading");
    const responseCard = document.getElementById("responseCard");
    const responseContent = document.getElementById("responseContent");
    const submitButton = document.getElementById("submitButton");

    form.addEventListener("submit", async function (event) {

        event.preventDefault();

        const animal = document.getElementById("animal").value.trim();
        const question = document.getElementById("question").value.trim();

        if (!animal || !question) {

            alert("Please fill in both fields.");

            return;

        }

        loading.classList.remove("hidden");
        responseCard.classList.add("hidden");

        submitButton.disabled = true;
        submitButton.innerHTML = "Thinking...";

        try {

            const response = await fetch("http://127.0.0.1:8000/chat/", {

                method: "POST",

                headers: {

                    "Content-Type": "application/json"

                },

                body: JSON.stringify({

                    animal: animal,
                    question: question

                })

            });

            if (!response.ok) {

                throw new Error("Backend returned an error.");

            }

            const result = await response.json();

            responseContent.innerHTML = formatResponse(result);

            responseCard.classList.remove("hidden");

            responseCard.scrollIntoView({

                behavior: "smooth"

            });

        }

        catch (error) {

            responseContent.innerHTML = `

                <h3>Connection Error</h3>

                <p>

                Unable to connect to the backend.

                Make sure the FastAPI server is running.

                </p>

                <p>

                Error: ${error.message}

                </p>

            `;

            responseCard.classList.remove("hidden");

        }

        finally {

            loading.classList.add("hidden");

            submitButton.disabled = false;

            submitButton.innerHTML = "🔍 Ask Animus";

        }

    });

});

function formatResponse(text) {

    if (typeof text !== "string") {

        text = JSON.stringify(text, null, 2);

    }

    text = escapeHtml(text);

    text = text.replace(/^# (.*)$/gm, "<h1>$1</h1>");
    text = text.replace(/^## (.*)$/gm, "<h2>$1</h2>");
    text = text.replace(/^### (.*)$/gm, "<h3>$1</h3>");

    text = text.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");

    text = text.replace(/\*(.*?)\*/g, "<em>$1</em>");

    text = text.replace(/\n/g, "<br>");

    return text;

}

function escapeHtml(text) {

    return text

        .replace(/&/g, "&amp;")

        .replace(/</g, "&lt;")

        .replace(/>/g, "&gt;");

}
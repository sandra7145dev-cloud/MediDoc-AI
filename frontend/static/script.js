
// ==========================================
// 1. SESSION MANAGEMENT
// ==========================================

// Generate a unique session ID if one does not exist.
let sessionId = localStorage.getItem("medidoc_session_id");

if (!sessionId) {
    sessionId = "medidoc_" + crypto.randomUUID();
    localStorage.setItem("medidoc_session_id", sessionId);
}


// ==========================================
// 2. GET HTML ELEMENTS
// ==========================================

const chatMessages = document.getElementById("chat-messages");
const chatForm = document.getElementById("chat-form");
const userInput = document.getElementById("user-input");
const sendButton = document.getElementById("send-button");

const fileUpload = document.getElementById("file-upload");
const uploadStatus = document.getElementById("upload-status");

const resetButton = document.getElementById("reset-chat");


// ==========================================
// 3. DISPLAY CHAT MESSAGES
// ==========================================

function addMessage(role, content, sources = []) {

    // Remove the welcome message when conversation starts.
    const welcomeMessage = document.querySelector(".welcome-message");

    if (welcomeMessage) {
        welcomeMessage.remove();
    }

    const messageDiv = document.createElement("div");

    messageDiv.classList.add("message");

    const roleLabel = document.createElement("span");
    roleLabel.classList.add("message-role");

    roleLabel.textContent =
        role === "user" ? "You" : "MediDoc AI";

    const messageText = document.createElement("div");

    // textContent prevents document content from being treated as HTML.
    if (role === "assistant") {
    const html = marked.parse(content);
    messageText.innerHTML = DOMPurify.sanitize(html);
} else {
    messageText.textContent = content;
}

    messageDiv.classList.add(
        role === "user" ? "user-message" : "assistant-message"
    );

    messageDiv.appendChild(roleLabel);
    messageDiv.appendChild(messageText);

    // Display source information for assistant responses.
    if (role === "assistant" && sources.length > 0) {

        const sourceDiv = document.createElement("div");
        sourceDiv.classList.add("message-sources");

        const sourceHeading = document.createElement("strong");
        sourceHeading.textContent = "Sources: ";

        sourceDiv.appendChild(sourceHeading);

        const sourceText = document.createElement("span");

        sourceText.textContent = sources.map(source => {
            let details = source.filename || "Unknown document";

            if (source.page !== null && source.page !== undefined) {
                details += ` (Page ${source.page})`;
            }

            return details;
        }).join(", ");

        sourceDiv.appendChild(sourceText);
        messageDiv.appendChild(sourceDiv);
    }

    chatMessages.appendChild(messageDiv);

    // Automatically scroll to the latest message.
    chatMessages.scrollTop = chatMessages.scrollHeight;
}


// ==========================================
// 4. LOAD PREVIOUS CHAT HISTORY
// ==========================================

async function loadChatHistory() {

    try {

        const response = await fetch(
            `/history/${encodeURIComponent(sessionId)}`
        );

        if (!response.ok) {
            throw new Error("Unable to load chat history.");
        }

        const data = await response.json();

        if (data.history.length > 0) {

            chatMessages.innerHTML = "";

            data.history.forEach(message => {

                addMessage(
                    message.role,
                    message.content
                );

            });
        }

    } catch (error) {

        console.error("History loading error:", error);

    }
}


// ==========================================
// 5. SEND A QUESTION TO FASTAPI
// ==========================================

chatForm.addEventListener("submit", async function(event) {

    event.preventDefault();

    const question = userInput.value.trim();

    if (!question) {
        return;
    }

    // Display the user's question immediately.
    addMessage("user", question);

    userInput.value = "";
    sendButton.disabled = true;
    sendButton.textContent = "Sending...";

    try {

        const response = await fetch("/chat", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                session_id: sessionId,
                question: question
            })

        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Chat request failed.");
        }

        // Display the AI answer and its sources.
        addMessage(
            "assistant",
            data.answer,
            data.sources
        );

    } catch (error) {

        addMessage(
            "assistant",
            "Sorry, something went wrong: " + error.message
        );

    } finally {

        sendButton.disabled = false;
        sendButton.textContent = "Send";
        userInput.focus();

    }

});


// ==========================================
// 6. UPLOAD A DOCUMENT
// ==========================================

fileUpload.addEventListener("change", async function() {

    const file = fileUpload.files[0];

    if (!file) {
        return;
    }

    const formData = new FormData();

    formData.append("file", file);
    formData.append("session_id", sessionId);

    uploadStatus.textContent = "Uploading and processing...";

    try {

        const response = await fetch("/upload", {

            method: "POST",
            body: formData

        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Document upload failed.");
        }

        uploadStatus.textContent =
            `${data.filename} uploaded successfully (${data.chunks_created} chunks).`;

        addMessage(
            "assistant",
            `Document "${data.filename}" has been uploaded and processed successfully. You can now ask questions about it.`
        );

    } catch (error) {

        uploadStatus.textContent = "Upload failed: " + error.message;

    } finally {

        // Allow the same file to be selected again.
        fileUpload.value = "";

    }

});


// ==========================================
// 7. CLEAR CHAT HISTORY
// ==========================================

resetButton.addEventListener("click", async function() {

    const confirmed = confirm(
        "Are you sure you want to clear this conversation?"
    );

    if (!confirmed) {
        return;
    }

    resetButton.disabled = true;

    try {

        const formData = new FormData();

        formData.append("session_id", sessionId);

        const response = await fetch("/reset", {

            method: "POST",
            body: formData

        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Unable to clear chat.");
        }

        // Clear messages from the visible chat window.
        chatMessages.innerHTML = `
            <div class="welcome-message">
                <h2>Welcome to MediDoc AI!</h2>
                <p>Upload a medical reference document and ask questions about its contents.</p>
                <p class="welcome-hint">Start by uploading a PDF, TXT or DOCX file.</p>
            </div>
        `;

        uploadStatus.textContent =
            "Chat cleared. Uploaded documents are still available.";

    } catch (error) {

        alert("Reset failed: " + error.message);

    } finally {

        resetButton.disabled = false;

    }

});


// ==========================================
// 8. INITIALIZE THE APPLICATION
// ==========================================

// Load previous messages when the page opens.
loadChatHistory();

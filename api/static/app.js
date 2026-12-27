/*
  app.js — Phase 6: the page logic.

  Flow:
    1. The user submits the form -> handleSubmit().
    2. askQuestion() sends {"question": "..."} to POST /ask and waits (~8-15 s).
    3. renderAnswer() draws the sentences with their citations;
       renderSources() draws the legal text of every cited source.
    4. If the API fails, errorMessage() turns the error into a readable message.

  Security rule: every text that comes from the user or the LLM is inserted
  with textContent, NEVER innerHTML. textContent shows "<script>" as plain
  letters; innerHTML would run it (XSS).
*/

// The page elements this file reads or changes (their ids are in index.html).
const form = document.getElementById("ask-form");
const questionInput = document.getElementById("question");
const button = document.getElementById("ask-button");
const statusBox = document.getElementById("status");
const answerBox = document.getElementById("answer");
const sourcesSection = document.getElementById("sources-section");
const sourcesBox = document.getElementById("sources");


/**
 * Sends one question to the API and waits for its reply.
 *
 * "async" + "await": fetch() takes seconds; "await" pauses THIS function
 * until the reply arrives, without freezing the page.
 *
 * Input:  question (string).
 * Output: {ok, status, body}. body is the parsed JSON, or null if the reply
 *         was not JSON (e.g. a 500 "Internal Server Error" in plain text).
 * Example:
 *   await askQuestion("¿El aguinaldo paga ISR?")
 *   -> {ok: true, status: 200, body: {sentences: [...], abstained: false, ...}}
 */
async function askQuestion(question) {
  const response = await fetch("/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question: question }),
  });

  let body = null;
  try {
    body = await response.json();
  } catch (error) {
    body = null;  // not JSON: errorMessage() handles it with the status code
  }
  return { ok: response.ok, status: response.status, body: body };
}


/**
 * Turns a failed reply into a message for the user.
 *
 * Input:  status (number), body (object or null).
 * Output: string.
 * Example:
 *   errorMessage(422, {detail: [{msg: "String should have at most 1000 characters"}]})
 *   -> "La pregunta está vacía o es muy larga (máximo 1000 caracteres)."
 */
function errorMessage(status, body) {
  if (status === 422) {
    return "La pregunta está vacía o es muy larga (máximo 1000 caracteres).";
  }
  if (status === 429) {
    // The API's global daily cap (protects the OpenAI budget of this public demo).
    return "Se alcanzó el límite diario de preguntas de esta demo. Intenta mañana.";
  }
  return `Ocurrió un error en el servidor (código ${status}). Intenta de nuevo.`;
}


/**
 * Removes the previous answer and sources from the page.
 *
 * Input:  none.
 * Output: none.
 * Example:
 *   clearResults()  // the page shows only the form again
 */
function clearResults() {
  answerBox.replaceChildren();  // removes every child element
  answerBox.classList.remove("abstained");
  sourcesBox.replaceChildren();
  sourcesSection.hidden = true;
}


/**
 * Draws the answer: one paragraph per sentence, each citation as a small label.
 *
 * Input:  data (object): the API reply, {sentences, abstained, sources, latency_seconds}.
 * Output: none (changes the page).
 * Example:
 *   renderAnswer({sentences: [{text: "Está exento.", citations: ["LISR 93"]}], abstained: false, ...})
 *   -> <p>Está exento. <span class="citation">LISR 93</span></p>
 */
function renderAnswer(data) {
  if (data.abstained) {
    answerBox.classList.add("abstained");
  }

  for (const sentence of data.sentences) {
    const paragraph = document.createElement("p");
    paragraph.textContent = sentence.text;  // textContent: never runs HTML

    for (const label of sentence.citations) {
      const chip = document.createElement("span");
      chip.className = "citation";
      chip.textContent = label;
      paragraph.appendChild(chip);
    }
    answerBox.appendChild(paragraph);
  }
}


/**
 * Draws every cited source as a collapsible box with its legal text.
 *
 * Input:  sources (array): [{label, text}], text is null if the cited label
 *         was not among the chunks the LLM read.
 * Output: none (changes the page).
 * Example:
 *   renderSources([{label: "LISR 93", text: "Artículo 93. ..."}])
 *   -> <details><summary>LISR 93</summary><div>Artículo 93. ...</div></details>
 */
function renderSources(sources) {
  if (sources.length === 0) {
    return;  // abstentions have no sources: keep the section hidden
  }

  for (const source of sources) {
    const box = document.createElement("details");
    const title = document.createElement("summary");
    title.textContent = source.label;

    const text = document.createElement("div");
    text.className = "source-text";
    if (source.text === null) {
      text.textContent = "Esta cita no estaba entre los fragmentos que leyó el modelo.";
    } else {
      text.textContent = source.text;
    }

    box.appendChild(title);
    box.appendChild(text);
    sourcesBox.appendChild(box);
  }
  sourcesSection.hidden = false;
}


/**
 * Runs when the user submits the form: ask, wait, draw.
 *
 * Input:  event (SubmitEvent): sent by the browser.
 * Output: none.
 * Example:
 *   The user writes a question and clicks "Preguntar".
 */
async function handleSubmit(event) {
  // Without this, the browser would reload the page (the old default for forms).
  event.preventDefault();

  clearResults();
  statusBox.classList.remove("error");
  statusBox.textContent = "Buscando en la ley… (puede tardar unos 10 segundos)";
  // Disabled while waiting: a second click would send a second paid request.
  button.disabled = true;

  try {
    const reply = await askQuestion(questionInput.value);
    if (reply.ok) {
      statusBox.textContent = `Respondido en ${reply.body.latency_seconds} s`;
      renderAnswer(reply.body);
      renderSources(reply.body.sources);
    } else {
      statusBox.classList.add("error");
      statusBox.textContent = errorMessage(reply.status, reply.body);
    }
  } catch (error) {
    // fetch() itself failed: the server is off or there is no internet.
    statusBox.classList.add("error");
    statusBox.textContent = "No se pudo conectar con el servidor.";
  } finally {
    // "finally" runs in every case (success or error), so the button always comes back.
    button.disabled = false;
  }
}

form.addEventListener("submit", handleSubmit);

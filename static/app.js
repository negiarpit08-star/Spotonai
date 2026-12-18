/* MedVoice front-end: live voice conversation (speak <-> listen loop) + typing + chat UI */
(() => {
  const $ = (s) => document.querySelector(s);
  const csrf = document.querySelector('meta[name="csrf-token"]').content;

  const log = $("#log"), form = $("#form"), textEl = $("#text"), micBtn = $("#mic");
  const chipsEl = $("#chips"), emergEl = $("#emerg");
  const langEl = $("#lang"), speakToggle = $("#speakToggle");
  const rateEl = $("#rate"), micNote = $("#micNote"), statusEl = $("#status"), startBtn = $("#startVoice");

  let state, transcript;
  let busy = false, listening = false, recognition = null;
  let convo = false;            // live voice conversation on/off
  let silentRetries = 0;        // consecutive times nothing was heard
  let suppressRestart = false;  // true while the user is typing instead of talking
  let lastError = "";

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const setStatus = (t) => { statusEl.textContent = t; };

  const root = $("#root");
  const LAST = (root.dataset.lastSymptoms || "").split("|").filter(Boolean);
  const LAST_AGO = root.dataset.lastAgo || "";
  const niceList = (a) => (a.length > 1 ? a.slice(0, -1).join(", ") + " and " + a[a.length - 1] : a[0] || "");
  const PROMPT = "Please tell me what symptoms you have.";

  // No "welcome" here (that lives on the dashboard). Only the follow-up about the previous problem.
  const opening = () => {
    if (state && state.checkin && LAST.length) {
      const ago = LAST_AGO ? LAST_AGO.charAt(0).toUpperCase() + LAST_AGO.slice(1) : "Earlier";
      return `${ago} you told me about ${niceList(LAST)}. How is your health now? Are you feeling better, the same, or worse?`;
    }
    return PROMPT;
  };

  function resetState(initial = false) {
    state = { symptoms: [], denied: [], pending: null, asked: 0, conv_id: null, checkin: initial && LAST.length > 0 };
    transcript = [];
    log.innerHTML = "";
    renderSymptoms();
    emergEl.hidden = true;
    $("#examples").hidden = false;
    addBubble("assistant", opening());
  }

  /* ---------------- chat UI ---------------- */
  function addBubble(role, text) {
    const d = document.createElement("div");
    d.className = "bubble " + role;
    d.textContent = text;
    log.appendChild(d);
    log.scrollTop = log.scrollHeight;
    return d;
  }

  function renderSymptoms() {
    chipsEl.innerHTML = "";
    if (!state.symptoms.length) {
      chipsEl.innerHTML = '<span class="muted">None yet</span>';
      return;
    }
    state.symptoms.forEach((s) => {
      const c = document.createElement("span");
      c.className = "chip";
      c.textContent = s + " ";
      const x = document.createElement("button");
      x.type = "button"; x.className = "x"; x.title = "Remove"; x.textContent = "×";
      x.onclick = () => {
        state.symptoms = state.symptoms.filter((v) => v !== s);
        state.denied.push(s);
        state.pending = null;
        if (!state.symptoms.length) {
          renderSymptoms();
        } else {
          send("", true);
        }
      };
      c.appendChild(x);
      chipsEl.appendChild(c);
    });
  }

  /* ---------------- speech output (assistant talks, female Indian English voice) ---------------- */
  let speakToken = 0;
  const voiceNameEl = $("#voiceName");

  function stopSpeaking() {
    speakToken++;
    if ("speechSynthesis" in window) speechSynthesis.cancel();
  }

  function speakOne(text, quiet = false) {
    return new Promise((resolve) => {
      const { u, voice } = MedVoice.utterance(text, parseFloat(rateEl.value) || 1);
      if (voiceNameEl) voiceNameEl.textContent = voice ? "Voice: " + voice.name : "Voice: browser default";
      let started = false, done = false, wd = null;
      const finish = () => { if (done) return; done = true; clearTimeout(wd); resolve(); };
      u.onstart = () => { started = true; };
      u.onend = u.onerror = finish;
      // if the browser never starts speaking, don't hang the conversation
      wd = setTimeout(() => {
        if (!started) {
          speechSynthesis.cancel();
          if (!quiet) micNote.textContent = "The browser could not play speech. Check your volume, the tab isn't muted, and try 🔊 Test voice.";
          finish();
        }
      }, 3500);
      speechSynthesis.speak(u);
    });
  }

  // Speaks sentence by sentence (avoids Chrome cutting off long text)
  async function speak(text, quiet = false) {
    if (!speakToggle.checked || !("speechSynthesis" in window)) return;
    stopSpeaking();
    const token = speakToken;
    speechSynthesis.resume();
    await sleep(150); // Chrome drops speech started in the same instant as cancel()
    if (token !== speakToken) return;
    const parts = (text.match(/[^.!?]+[.!?]*/g) || [text]).map((s) => s.trim()).filter(Boolean);
    setStatus("🔊 Speaking…");
    for (const p of parts) {
      if (token !== speakToken) break;
      await speakOne(p, quiet);
    }
    if (token === speakToken) setStatus("");
  }

  /* ---------------- speech input (user talks) ---------------- */
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  const FATAL = ["not-allowed", "service-not-allowed", "audio-capture"];

  if (!SR) {
    micBtn.disabled = true;
    startBtn.disabled = true;
    micNote.textContent = "Voice input needs Chrome, Edge or Safari. You can still type your symptoms.";
  } else {
    recognition = new SR();
    recognition.interimResults = true;
    recognition.continuous = false;
    recognition.maxAlternatives = 1;

    let finalText = "";
    recognition.onstart = () => {
      listening = true; lastError = ""; finalText = "";
      micBtn.classList.add("live");
      setStatus("🎙 Listening… speak now");
    };
    recognition.onresult = (e) => {
      let interim = "";
      finalText = "";
      for (const r of e.results) {
        if (r.isFinal) finalText += r[0].transcript; else interim += r[0].transcript;
      }
      textEl.value = (finalText || interim).trim();
    };
    recognition.onerror = (e) => {
      lastError = e.error;
      const m = {
        "not-allowed": "Microphone permission was denied. Click the 🔒 icon in the address bar and allow the microphone.",
        "service-not-allowed": "Speech service is blocked in this browser.",
        "no-speech": "",
        "audio-capture": "No microphone found.",
        "network": "Speech recognition needs an internet connection.",
        "aborted": "",
      };
      if (m[e.error] !== undefined) micNote.textContent = m[e.error]; else micNote.textContent = "Speech error: " + e.error;
    };
    recognition.onend = async () => {
      listening = false;
      micBtn.classList.remove("live");
      const heard = finalText.trim();
      finalText = "";
      if (heard) {
        silentRetries = 0;
        micNote.textContent = "";
        setStatus("");
        send(heard);
        return;
      }
      setStatus("");
      if (!convo || suppressRestart || busy) return;
      if (FATAL.includes(lastError)) { endConvo(); return; }
      // nothing heard: try again a couple of times, then pause politely
      silentRetries++;
      if (silentRetries <= 2) {
        await sleep(350);
        startListening();
      } else {
        const msg = "I'm still here. Press the mic or type whenever you're ready.";
        addBubble("assistant", msg);
        endConvo();
        await speak(msg);
      }
    };
  }

  function startListening() {
    if (!recognition || listening || busy) return;
    stopSpeaking();
    suppressRestart = false;
    recognition.lang = langEl.value;
    textEl.value = "";
    try { recognition.start(); } catch (_) { /* already started */ }
  }

  micBtn.addEventListener("click", () => {
    if (listening) { recognition.stop(); return; }
    silentRetries = 0;
    startListening();
  });

  // typing takes over from the microphone (voice OR text, your choice each turn)
  textEl.addEventListener("input", () => {
    if (listening) { suppressRestart = true; recognition.abort(); micNote.textContent = ""; }
  });

  /* ---------------- live conversation mode ---------------- */
  function endConvo() {
    convo = false;
    startBtn.textContent = "🎙 Start voice conversation";
    startBtn.classList.remove("on");
    if (listening && recognition) { suppressRestart = true; recognition.abort(); }
    setStatus("");
  }

  startBtn.addEventListener("click", async () => {
    if (convo) { stopSpeaking(); endConvo(); return; }
    if (!recognition) return;
    convo = true;
    silentRetries = 0;
    speakToggle.checked = true;
    startBtn.textContent = "⏹ End voice conversation";
    startBtn.classList.add("on");
    if (!state.symptoms.length && transcript.length === 0) {
      log.innerHTML = "";
      addBubble("assistant", opening());
      await speak(opening());
    } else {
      const again = "I'm listening.";
      await speak(again);
    }
    if (convo) startListening();
  });

  /* ---------------- talk to the server ---------------- */
  async function send(message, recheck = false) {
    if (busy) return;
    if (!message && !recheck) return;
    busy = true;
    stopSpeaking();
    $("#examples").hidden = true;
    if (message) {
      addBubble("user", message);
      transcript.push({ role: "user", text: message });
    }
    textEl.value = "";
    setStatus("🧠 Thinking…");
    const thinking = addBubble("assistant", "…");
    thinking.classList.add("thinking");

    let data;
    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-CSRF-Token": csrf },
        body: JSON.stringify({
          message, recheck,
          symptoms: state.symptoms, denied: state.denied, pending: state.pending,
          asked: state.asked, conv_id: state.conv_id, checkin: state.checkin,
          transcript: transcript.slice(-20),
        }),
      });
      if (res.status === 401) { location.href = "/login"; return; }
      data = await res.json();
      if (!res.ok) throw new Error(data.error || "Request failed");
    } catch (err) {
      thinking.remove();
      busy = false;
      setStatus("");
      const msg = "Sorry, something went wrong: " + err.message;
      addBubble("assistant", msg);
      return;
    }

    Object.assign(state, {
      symptoms: data.symptoms, denied: data.denied, pending: data.pending,
      asked: data.asked, conv_id: data.conv_id, checkin: false,
    });
    thinking.remove();
    addBubble("assistant", data.reply);
    transcript.push({ role: "assistant", text: data.reply });
    renderSymptoms();
    emergEl.hidden = !data.emergency;
    busy = false;

    await speak(data.reply);

    // all symptoms collected: open the separate diagnosis report page
    if (data.report_url) {
      if (convo) endConvo();
      setStatus("Opening your diagnosis report…");
      window.location.href = data.report_url;
      return;
    }

    // the conversation loop: after talking, listen again unless we're done
    if (data.final || data.emergency) {
      if (convo) endConvo();
    } else if (convo && recognition) {
      silentRetries = 0;
      await sleep(250);
      startListening();
    }
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    suppressRestart = true;
    send(textEl.value.trim());
  });
  document.querySelectorAll(".btnchip").forEach((b) => (b.onclick = () => send(b.textContent)));
  $("#newBtn").onclick = () => {
    stopSpeaking();
    if (listening && recognition) { suppressRestart = true; recognition.abort(); }
    const wasConvo = convo;
    resetState();
    if (wasConvo) {
      speak(opening()).then(() => { if (convo) startListening(); });
    }
  };
  $("#testVoice").onclick = async () => {
    speakToggle.checked = true;
    micNote.textContent = "";
    await speak("Hello! If you can hear this, my voice is working.");
  };
  setTimeout(() => {
    if ("speechSynthesis" in window && speechSynthesis.getVoices().length === 0) {
      micNote.textContent = "No speech voices were found in this browser. Try Chrome or Edge, or install a Windows text-to-speech voice.";
    }
  }, 2000);
  speakToggle.addEventListener("change", () => { if (!speakToggle.checked) stopSpeaking(); });
  langEl.addEventListener("change", () => { if (listening) { suppressRestart = true; recognition.abort(); } });

  resetState(true);
})();
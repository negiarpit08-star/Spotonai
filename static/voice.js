/* Shared voice picker: prefers a FEMALE Indian-English voice (e.g. Microsoft Heera / Neerja, Veena),
   then any female English voice, then any English voice. Used by the dashboard and the assistant. */
window.MedVoice = (() => {
  const FEMALE = /(heera|neerja|veena|swara|kalpana|priya|lekha|zira|aria|jenny|sonia|libby|hazel|susan|samantha|natasha|clara|karen|moira|fiona|tessa|emily|female|woman)/i;
  const MALE = /(ravi|prabhat|hemant|rishi|david|mark|george|james|guy|ryan|daniel|alex|fred|thomas|brian|christopher|eric|roger|\bmale\b|\bman\b)/i;

  const isFemale = (v) => FEMALE.test(v.name);
  const isMale = (v) => MALE.test(v.name) && !isFemale(v);
  const lang = (v) => String(v.lang || "").replace("_", "-").toLowerCase();
  const isIndian = (v) => lang(v) === "en-in" || (/english/i.test(v.name) && /india/i.test(v.name));
  const isEnglish = (v) => lang(v).startsWith("en");

  function pick() {
    if (!("speechSynthesis" in window)) return null;
    const vs = speechSynthesis.getVoices() || [];
    const tiers = [
      vs.filter((v) => isIndian(v) && isFemale(v)),
      vs.filter((v) => isIndian(v) && !isMale(v)),
      vs.filter((v) => isEnglish(v) && isFemale(v)),
      vs.filter((v) => isEnglish(v) && !isMale(v)),
      vs.filter(isIndian),
      vs.filter(isEnglish),
    ];
    for (const t of tiers) {
      if (t.length) {
        // local voices first: they work offline and never fail silently
        return [...t].sort((a, b) => Number(b.localService) - Number(a.localService))[0];
      }
    }
    return null;
  }

  function utterance(text, rate = 1) {
    const u = new SpeechSynthesisUtterance(text);
    const voice = pick();
    if (voice) {
      u.voice = voice;
      u.lang = voice.lang;
      u.pitch = isFemale(voice) ? 1 : 1.2; // slightly higher pitch if no female voice is installed
    } else {
      u.lang = "en-IN";
      u.pitch = 1.2;
    }
    u.rate = rate;
    u.volume = 1;
    return { u, voice };
  }

  if ("speechSynthesis" in window) {
    speechSynthesis.getVoices();
    speechSynthesis.onvoiceschanged = () => speechSynthesis.getVoices();
  }
  return { pick, utterance };
})();

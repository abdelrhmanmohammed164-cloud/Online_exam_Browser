// Exam rules: turns what the camera and microphone see into
// green / yellow / red, counts warnings and decides when to remove
// the student. It has no browser code, so it can be tested on its own.

export const REASONS = {
  LOOKING_AWAY:      { en: "Looked away from the screen for too long", ar: "بصيت بعيد عن الشاشة مدة طويلة" },
  TOO_MANY_WARNINGS: { en: "Exceeded the allowed warnings",      ar: "عدّيت عدد التحذيرات المسموح" },
  NO_FACE:           { en: "No face in front of the camera",     ar: "وشك مكانش ظاهر قدام الكاميرا" },
  MULTIPLE_PEOPLE:   { en: "Another person detected",            ar: "ظهر شخص تاني في الكاميرا" },
  PHONE:             { en: "Mobile phone detected",              ar: "ظهر موبايل في الكاميرا" },
  TALKING:           { en: "Continuous talking detected",        ar: "اتسمع كلام متواصل في المايك" },
  TAB_SWITCH:        { en: "Left the exam tab",                  ar: "خرجت من صفحة الامتحان" },
  FULLSCREEN_EXIT:   { en: "Exited full screen",                 ar: "خرجت من وضع ملء الشاشة" },
  WINDOW_FOCUS:      { en: "Switched to another window",         ar: "فتحت أو ضغطت على شباك تاني" },
  CAMERA_OFF:        { en: "Camera or microphone stopped",       ar: "الكاميرا أو المايك اتقفلوا" },
  HEADPHONES:        { en: "Headphones or earbuds connected",    ar: "وصّل سماعات" },
  PAGE_CLOSED:       { en: "Closed the exam page",               ar: "قفلت صفحة الامتحان" },
};

export class ExamRules {
  constructor(cfg) {
    this.cfg = cfg;
    this.warnings = 0;
    this.kicked = null;
    this.away = false;         // currently in a yellow (looking away) episode
    this.awayStart = 0;
    this.lookStart = null;     // when the current look away began (before it becomes a warning)
    this.facingSince = null;
    this.held = {};            // start time of each condition that is currently true
    this.speechStart = null;
    this.lastSpeech = -Infinity;
    this.onWarning = () => {};
    this.onKick = () => {};
  }

  // How long (seconds) has `cond` been true without a break?
  _heldFor(key, cond, now) {
    if (!cond) { delete this.held[key]; return -Infinity; }  // never passes a ">= limit" check, even a limit of 0
    if (!(key in this.held)) this.held[key] = now;
    return now - this.held[key];
  }

  /**
   * o = { now, faces, lookingAway, persons, extraPersons, phone, speaking }
   * now is in seconds. Returns "green", "yellow" or "red".
   */
  update(o) {
    if (this.kicked) return "red";
    const c = this.cfg;
    const now = o.now;

    if (this._heldFor("noFace", o.faces === 0, now) >= c.NO_FACE_SECONDS) return this.kick("NO_FACE");
    if (this._heldFor("multiFace", o.faces > 1, now) >= c.MULTI_FACE_SECONDS) return this.kick("MULTIPLE_PEOPLE");
    if (this._heldFor("multiBody", (o.extraPersons || 0) > 0, now) >= c.EXTRA_PERSON_SECONDS) return this.kick("MULTIPLE_PEOPLE");
    if (this._heldFor("phone", o.phone, now) >= c.PHONE_SECONDS) return this.kick("PHONE");

    // Looking away: head or eyes in any direction (only judged with exactly one face)
    if (o.faces === 1 && o.lookingAway) {
      this.facingSince = null;
      if (this.lookStart === null) this.lookStart = now;
      // a short glance (reading the options, the question panel...) is not a warning
      if (!this.away && now - this.lookStart >= (c.LOOK_WARNING_SECONDS || 0)) {
        this.away = true;
        this.awayStart = this.lookStart;
        this.warnings++;
        if (this.warnings > c.MAX_WARNINGS) return this.kick("TOO_MANY_WARNINGS");
        this.onWarning(this.warnings);
      }
      if (now - this.lookStart >= c.LOOK_AWAY_LIMIT_SECONDS) return this.kick("LOOKING_AWAY");   // 5 s from the start of the look
    } else if (!this.away && o.faces === 1) {
      this.lookStart = null;                 // looked back before it became a warning
    } else if (this.away && o.faces === 1) {
      // Must look forward for a short moment before the episode ends,
      // so one flickering frame does not count as a new warning.
      if (this.facingSince === null) this.facingSince = now;
      if (now - this.facingSince >= c.FACING_RESET_SECONDS) {
        this.away = false;
        this.facingSince = null;
        this.lookStart = null;
      }
    }

    // Talking: short pauses between words still count as one stretch of talking
    if (o.speaking) {
      if (this.speechStart === null || now - this.lastSpeech > c.SPEECH_GAP_SECONDS) this.speechStart = now;
      this.lastSpeech = now;
      if (now - this.speechStart >= c.TALK_LIMIT_SECONDS) return this.kick("TALKING");
    } else if (this.speechStart !== null && now - this.lastSpeech > c.SPEECH_GAP_SECONDS) {
      this.speechStart = null;
    }

    return this.away ? "yellow" : "green";
  }

  kick(code) {
    if (this.kicked) return "red";
    this.kicked = { code, at: new Date() };
    this.onKick(this.kicked);
    return "red";
  }
}

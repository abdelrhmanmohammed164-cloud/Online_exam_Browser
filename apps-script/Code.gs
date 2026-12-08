/**
 * Exam Monitor backend (Google Apps Script, bound to a Google Sheet).
 *
 * The exam server (server.py) sends it these actions:
 *   check    is this ID allowed to enter? (not used before, and on the list if there is one)
 *   start    register the ID and return the Google Form link
 *   warning  update the warning count
 *   kick     mark the student as removed and save the screenshot to Drive
 *   finish   mark the exam as completed
 *
 * Setup: paste your form link below, run setup() once, then
 * Deploy > New deployment > Web app (Execute as: Me, Who has access: Anyone).
 */

// The Google Form link (the normal "Send" link). It is only given to a
// student after their ID has been accepted, and never shown in the website code.
const FORM_URL = "PASTE_GOOGLE_FORM_LINK_HERE";

const RESULTS_SHEET = "Results";
const STUDENTS_SHEET = "Allowed Students";   // leave it empty to allow any ID (once)
const FOLDER_NAME = "Exam Monitor Screenshots";
const HEADERS = ["Student ID", "Name", "Status", "Started", "Ended", "Reason",
                 "Warnings", "Screenshot", "Browser", "Token", "Score"];
const COL = { ID: 1, NAME: 2, STATUS: 3, STARTED: 4, ENDED: 5, REASON: 6,
              WARNINGS: 7, SHOT: 8, BROWSER: 9, TOKEN: 10, SCORE: 11 };

/** Run this once from the editor. It creates the sheets and the Drive folder. */
function setup() {
  const ss = SpreadsheetApp.getActive();
  const results = ss.getSheetByName(RESULTS_SHEET) || ss.insertSheet(RESULTS_SHEET);
  results.getRange(1, 1, 1, HEADERS.length).setValues([HEADERS]).setFontWeight("bold");
  results.setFrozenRows(1);
  results.getRange("A:A").setNumberFormat("@");   // keep IDs as text (no 1.2E+8)

  const students = ss.getSheetByName(STUDENTS_SHEET) || ss.insertSheet(STUDENTS_SHEET);
  if (students.getLastRow() === 0) {
    students.getRange(1, 1, 1, 2).setValues([["Student ID", "Name"]]).setFontWeight("bold");
  }
  students.getRange("A:A").setNumberFormat("@");
  getFolder_();
}

function doGet() {
  return ContentService.createTextOutput("Exam monitor backend is running.");
}

function doPost(e) {
  let data;
  try {
    data = JSON.parse(e.postData.contents);
  } catch (err) {
    return json_({ ok: false, message: "Bad request" });
  }
  data.id = String(data.id || "").trim();

  const lock = LockService.getScriptLock();
  lock.waitLock(20000);   // one request at a time, so two tabs cannot both start
  try {
    switch (data.action) {
      case "check":   return json_(check_(data));
      case "start":   return json_(start_(data));
      case "warning": return json_(update_(data, "warning"));
      case "kick":    return json_(update_(data, "kick"));
      case "finish":  return json_(update_(data, "finish"));
      default:        return json_({ ok: false, message: "Unknown action" });
    }
  } catch (err) {
    return json_({ ok: false, message: String(err) });
  } finally {
    lock.releaseLock();
  }
}

function check_(data) {
  if (!data.id) return { ok: false, message: "اكتب الـ ID." };

  const students = SpreadsheetApp.getActive().getSheetByName(STUDENTS_SHEET);
  if (students && students.getLastRow() > 1) {
    const ids = students.getRange(2, 1, students.getLastRow() - 1, 1).getValues()
      .map(r => String(r[0]).trim());
    if (ids.indexOf(data.id) === -1) {
      return { ok: false, message: "الـ ID ده مش موجود في قايمة الطلاب المسموح لهم." };
    }
  }
  if (findRow_(data.id) > 0) {
    return { ok: false, message: "الـ ID ده دخل الامتحان قبل كده، ومسموح بمرة واحدة بس." };
  }
  return { ok: true };
}

function start_(data) {
  const c = check_(data);
  if (!c.ok) return c;

  const token = Utilities.getUuid();
  sheet_().appendRow([data.id, data.name || "", "In exam", now_(), "", "", 0, "",
                      String(data.browser || "").slice(0, 200), token]);
  return { ok: true, token: token, formUrl: embedUrl_(FORM_URL) };
}

function update_(data, action) {
  const row = findRow_(data.id);
  if (row < 0) return { ok: false, message: "Unknown ID" };
  const sh = sheet_();
  if (sh.getRange(row, COL.TOKEN).getValue() !== data.token) return { ok: false, message: "Bad token" };

  const status = sh.getRange(row, COL.STATUS).getValue();
  const inExam = status === "In exam";

  if (action === "warning" && inExam) {
    sh.getRange(row, COL.WARNINGS).setValue(data.warnings);
  }

  if (action === "kick") {
    // The page sends "kick" twice: first a quick beacon, then again with the
    // screenshot. The first one sets the status, the second adds the picture.
    if (inExam) {
      sh.getRange(row, COL.STATUS, 1, 5).setValues([["Kicked", sh.getRange(row, COL.STARTED).getValue(),
        now_(), data.reason || "", data.warnings || 0]]);
    }
    if (data.image && !sh.getRange(row, COL.SHOT).getValue()) {
      const name = data.id + "_" + Utilities.formatDate(new Date(), tz_(), "yyyyMMdd_HHmmss") + ".jpg";
      const blob = Utilities.newBlob(Utilities.base64Decode(data.image), "image/jpeg", name);
      const file = getFolder_().createFile(blob);
      sh.getRange(row, COL.SHOT).setValue(file.getUrl());
    }
  }

  if (data.score && (action === "kick" || action === "finish")) {
    sh.getRange(row, COL.SCORE).setValue("'" + data.score);   // e.g. 8/10 (text, not a date)
  }

  if (action === "finish" && inExam) {
    sh.getRange(row, COL.STATUS).setValue("Completed");
    sh.getRange(row, COL.ENDED).setValue(now_());
    sh.getRange(row, COL.WARNINGS).setValue(data.warnings || 0);
  }
  return { ok: true };
}

/* ---------- helpers ---------- */

function sheet_() {
  return SpreadsheetApp.getActive().getSheetByName(RESULTS_SHEET);
}

function findRow_(id) {
  const sh = sheet_();
  const last = sh.getLastRow();
  if (last < 2) return -1;
  const ids = sh.getRange(2, COL.ID, last - 1, 1).getValues();
  for (let i = 0; i < ids.length; i++) {
    if (String(ids[i][0]).trim() === id) return i + 2;
  }
  return -1;
}

function getFolder_() {
  const props = PropertiesService.getScriptProperties();
  const id = props.getProperty("FOLDER_ID");
  if (id) {
    try { return DriveApp.getFolderById(id); } catch (e) { /* deleted: make a new one */ }
  }
  const folder = DriveApp.createFolder(FOLDER_NAME);
  props.setProperty("FOLDER_ID", folder.getId());
  return folder;
}

// Google Forms must be opened with embedded=true to load inside the page
function embedUrl_(url) {
  if (url.indexOf("embedded=true") !== -1) return url;
  return url + (url.indexOf("?") === -1 ? "?" : "&") + "embedded=true";
}

function tz_() { return Session.getScriptTimeZone(); }
function now_() { return Utilities.formatDate(new Date(), tz_(), "yyyy-MM-dd HH:mm:ss"); }

function json_(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(ContentService.MimeType.JSON);
}

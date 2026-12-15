// Saves a file in a GitHub repository with the REST API (the contents
// endpoint), using a token the user made for that repository. The phone app
// uses it to send its analysis data (no pictures) to a private repository,
// where it can be looked at on a computer (scripts/phone_data.py).
//
// The token is kept on the phone only: never put one in this code (the app is
// served publicly) or in a file that is uploaded.

export const GITHUB_API = 'https://api.github.com';

// "owner/name" from what was typed (also a github.com link), or null.
export function parseRepo(text) {
  const repo = String(text || '').trim()
    .replace(/^https?:\/\/github\.com\//i, '').replace(/\/+$/, '').replace(/\.git$/i, '');
  return /^[A-Za-z0-9-]+\/[A-Za-z0-9._-]+$/.test(repo) ? repo : null;
}

// Base64 of the text's UTF-8 bytes, as the contents endpoint wants.
export function base64Utf8(text) {
  const bytes = new TextEncoder().encode(text);
  let binary = '';
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}

// Where a video's analysis goes: uploads/<UTC date and time>_<video name>.json.
// The same video analysed at the same time always gets the same path, so
// uploading again (after correcting shots) replaces the file.
export function uploadPath(videoName, date) {
  const stamp = new Date(date).toISOString().slice(0, 19).replace(/[:T]/g, '-');
  const base = String(videoName).replace(/\.[^.]+$/, '').replace(/[^\w.-]+/g, '_').slice(0, 60) || 'video';
  return `uploads/${stamp}_${base}.json`;
}

const MESSAGES = {
  401: '權杖不對或已經過期',
  403: '權杖沒有這個儲存庫的寫入權限（Contents: Read and write）',
  404: '找不到這個儲存庫，或權杖沒有它的權限',
  409: '儲存庫是空的：建立時請勾選「Add a README file」',
  422: 'GitHub 不接受這個檔案',
};

export class GitHubError extends Error {
  constructor(status) {
    super(MESSAGES[status] || `GitHub 回應 ${status}`);
    this.status = status;
  }
}

function request({ api = GITHUB_API, repo, token }, method, path, body, accept = 'application/vnd.github+json') {
  const headers = { Accept: accept, Authorization: `Bearer ${String(token).trim()}` };
  if (body !== undefined) headers['Content-Type'] = 'application/json';
  // no-store: a cached answer would give an old version id and the save would fail.
  return fetch(`${api}/repos/${repo}${path}`, { method, headers, body, cache: 'no-store' });
}

// Whether the repository can be reached with the token: { private }.
export async function checkRepo(target) {
  const r = await request(target, 'GET', '');
  if (!r.ok) throw new GitHubError(r.status);
  const data = await r.json();
  return { private: !!data.private };
}

// Creates the file at path, or replaces it. target: { api, repo, token }.
// Returns { path, updated }.
export async function uploadFile(target, path, text, message) {
  const url = `/contents/${path.split('/').map(encodeURIComponent).join('/')}`;
  // The object form gives the version id (sha) of files over 1 MB too.
  const old = await request(target, 'GET', url, undefined, 'application/vnd.github.object+json');
  let sha = null;
  if (old.ok) sha = (await old.json()).sha;
  else if (old.status !== 404) throw new GitHubError(old.status);
  const body = { message, content: base64Utf8(text) };
  if (sha) body.sha = sha;
  const r = await request(target, 'PUT', url, JSON.stringify(body));
  if (!r.ok) throw new GitHubError(r.status);
  return { path, updated: !!sha };
}

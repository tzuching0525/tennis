// Match scoring: a port of src/tennis_ai/scoring.py (points, games, sets,
// tiebreaks, server rotation, undo). The state is plain JSON so it can be
// kept in localStorage.

const POINT_NAMES = ['0', '15', '30', '40'];

export const DEFAULT_FORMAT = Object.freeze({
  sets_to_win: 2, // 2 = best of three, 3 = best of five, 1 = one set
  games_per_set: 6,
  tiebreak_at: 6, // games all; null = advantage sets
  tiebreak_points: 7,
  final_set: 'tiebreak', // 'tiebreak' | 'match_tiebreak' | 'advantage'
  match_tiebreak_points: 10,
  no_ad: false,
});

const freshState = (server) => ({
  sets: [], tiebreak_scores: [], games: [0, 0], points: [0, 0], server,
  tiebreak: 'none', tiebreak_first_server: null, winner: null,
});

export class Match {
  constructor(fmt = DEFAULT_FORMAT, firstServer = 0, names = ['A', 'B']) {
    this.fmt = { ...DEFAULT_FORMAT, ...fmt };
    this.names = names;
    this.s = freshState(firstServer);
    this.history = [];
  }

  static fromJSON(data) {
    const m = new Match(data.fmt, 0, data.names);
    m.s = data.s;
    m.history = data.history || [];
    return m;
  }

  toJSON() {
    return { fmt: this.fmt, names: this.names, s: this.s, history: this.history.slice(-200) };
  }

  setsWon() {
    const a = this.s.sets.filter(([x, y]) => x > y).length;
    return [a, this.s.sets.length - a];
  }

  pointWonBy(p) {
    if (p !== 0 && p !== 1) throw new Error('player must be 0 or 1');
    if (this.s.winner !== null) throw new Error('Match is already over');
    this.history.push(structuredClone(this.s));
    this.s.points[p] += 1;
    if (this.s.tiebreak !== 'none') this.tiebreakPoint(p);
    else this.gamePoint(p);
  }

  undo() {
    if (!this.history.length) return false;
    this.s = this.history.pop();
    return true;
  }

  gamePoint(p) {
    const mine = this.s.points[p]; const theirs = this.s.points[1 - p];
    const won = this.fmt.no_ad ? mine >= 4 : mine >= 4 && mine - theirs >= 2;
    if (won) this.gameWon(p);
  }

  gameWon(p) {
    const s = this.s;
    s.games[p] += 1;
    s.points = [0, 0];
    s.server = 1 - s.server;
    const g = s.games[p]; const o = s.games[1 - p];
    const tbAt = this.tiebreakAt();
    if (tbAt !== null && s.games[0] === tbAt && s.games[1] === tbAt) this.startTiebreak('set');
    else if (g >= this.fmt.games_per_set && g - o >= 2) this.setWon(p, null);
  }

  tiebreakAt() {
    if (this.isFinalSet() && this.fmt.final_set === 'advantage') return null;
    return this.fmt.tiebreak_at;
  }

  isFinalSet() {
    const [a, b] = this.setsWon();
    return a === b && a === this.fmt.sets_to_win - 1;
  }

  startTiebreak(kind) {
    this.s.tiebreak = kind;
    this.s.tiebreak_first_server = this.s.server;
    this.s.points = [0, 0];
  }

  tiebreakPoint(p) {
    const s = this.s;
    const target = s.tiebreak === 'match' ? this.fmt.match_tiebreak_points : this.fmt.tiebreak_points;
    const mine = s.points[p]; const theirs = s.points[1 - p];
    if (mine >= target && mine - theirs >= 2) {
      const tb = [s.points[0], s.points[1]];
      const first = s.tiebreak_first_server;
      const kind = s.tiebreak;
      s.tiebreak = 'none';
      s.points = [0, 0];
      s.server = 1 - (first !== null ? first : s.server);
      if (kind === 'match') s.games = p === 0 ? [1, 0] : [0, 1];
      else s.games[p] += 1;
      this.setWon(p, tb);
      return;
    }
    // The server changes after the first point, then every two points.
    const n = s.points[0] + s.points[1];
    const first = s.tiebreak_first_server !== null ? s.tiebreak_first_server : 0;
    s.server = Math.floor((n + 1) / 2) % 2 === 0 ? first : 1 - first;
  }

  setWon(p, tb) {
    const s = this.s;
    s.sets.push([s.games[0], s.games[1]]);
    s.tiebreak_scores.push(tb);
    s.games = [0, 0];
    s.tiebreak_first_server = null;
    if (this.setsWon()[p] === this.fmt.sets_to_win) s.winner = p;
    else if (this.isFinalSet() && this.fmt.final_set === 'match_tiebreak') this.startTiebreak('match');
  }

  pointText() {
    const s = this.s;
    if (s.winner !== null) return '';
    const [a, b] = s.points;
    if (s.tiebreak !== 'none') return `${a}-${b}`;
    if (a >= 3 && b >= 3) {
      if (a === b) return this.fmt.no_ad ? 'Deuce (決勝分)' : 'Deuce';
      return `Ad ${this.names[a > b ? 0 : 1]}`;
    }
    return `${POINT_NAMES[a]}-${POINT_NAMES[b]}`;
  }

  // Each player's point column on a scoreboard: 0/15/30/40/Ad, or the tiebreak count.
  pointCells() {
    const s = this.s;
    const [a, b] = s.points;
    if (s.winner !== null) return ['', ''];
    if (s.tiebreak !== 'none') return [String(a), String(b)];
    if (a >= 3 && b >= 3) return a === b ? ['40', '40'] : a > b ? ['AD', ''] : ['', 'AD'];
    return [POINT_NAMES[a], POINT_NAMES[b]];
  }

  // Finished sets as display text, e.g. ["6-4", "7-6(5)", "[10-8]"].
  setTexts() {
    return this.s.sets.map(([a, b], i) => {
      const tb = this.s.tiebreak_scores[i];
      if (tb && ((a === 1 && b === 0) || (a === 0 && b === 1))) return `[${tb[0]}-${tb[1]}]`;
      return `${a}-${b}${tb && Math.max(a, b) === this.fmt.games_per_set + 1 ? `(${Math.min(...tb)})` : ''}`;
    });
  }

  scoreText() {
    const parts = this.setTexts();
    const s = this.s;
    if (s.winner !== null) return `${parts.join(' ')}  勝者: ${this.names[s.winner]}`;
    if (s.tiebreak !== 'match') parts.push(`${s.games[0]}-${s.games[1]}`);
    const label = s.tiebreak === 'match' ? '搶十' : s.tiebreak === 'set' ? '搶七' : '';
    return `${parts.join(' ')} | ${label}${this.pointText()} | 發球: ${this.names[s.server]}`;
  }
}

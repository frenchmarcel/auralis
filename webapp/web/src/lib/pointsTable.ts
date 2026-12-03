// Source and receiver positions from a pasted or loaded table (text, CSV, TSV).

export type TableUnit = 'm' | 'cm' | 'mm';

export const UNIT_SCALE: Record<TableUnit, number> = { m: 1, cm: 0.01, mm: 0.001 };

export interface TablePoint {
  name?: string;
  group?: string;
  position: [number, number, number];
}

export interface ParsedTable {
  points: TablePoint[];
  errors: string[];
  /** Column roles read from a header line, or null when the lines have no header. */
  columns: string[] | null;
}

type Role = 'x' | 'y' | 'z' | 'name' | 'group';

const ROLE_ALIASES: Record<string, Role> = {
  x: 'x',
  posx: 'x',
  positionx: 'x',
  y: 'y',
  posy: 'y',
  positiony: 'y',
  z: 'z',
  posz: 'z',
  positionz: 'z',
  height: 'z',
  name: 'name',
  label: 'name',
  id: 'name',
  title: 'name',
  point: 'name',
  description: 'name',
  group: 'group',
  groupname: 'group',
  category: 'group',
};

const NUMBER = /^[-+]?(\d+([.]\d*)?|[.]\d+)(e[-+]?\d+)?$/i;

/** Split one line on `sep`, honouring double quotes ("Row A, seat 1"); null = whitespace. */
function splitLine(line: string, sep: string | null): string[] {
  if (sep === null) return line.split(/\s+/).filter(Boolean);
  const out: string[] = [];
  let cur = '';
  let quoted = false;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (quoted) {
      if (c === '"' && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else if (c === '"') quoted = false;
      else cur += c;
    } else if (c === '"' && !cur.trim()) {
      quoted = true;
      cur = '';
    } else if (c === sep) {
      out.push(cur.trim());
      cur = '';
    } else cur += c;
  }
  out.push(cur.trim());
  return out;
}

/** Tab, then semicolon, then comma, else whitespace: the first one found in the first line. */
function detectSeparator(line: string): string | null {
  for (const sep of ['\t', ';', ',']) if (line.includes(sep)) return sep;
  return null;
}

/** Number of a cell. With a tab or semicolon separator, a decimal comma is accepted (2,5). */
function toNumber(cell: string, sep: string | null): number {
  const t = sep === ',' ? cell.trim() : cell.trim().replace(/^([-+]?\d*),(\d+(e[-+]?\d+)?)$/i, '$1.$2');
  return NUMBER.test(t) ? Number(t) : NaN;
}

/** Role of a header cell ("X (m)", "pos_x", "Name"…), or null. */
function roleOf(cell: string): Role | null {
  const key = cell
    .toLowerCase()
    .replace(/[([{].*?[)\]}]/g, '')
    .replace(/[^a-z]/g, '');
  return ROLE_ALIASES[key] ?? null;
}

/**
 * Points of a table, one per line.
 *
 * - With a header line (e.g. "x,y,z,name,group"), the columns are read by name, in any order.
 *   A "group" column puts the points in groups of that name.
 * - Without one, a line is "x, y, z[, name]" or "name, x, y, z".
 * - Separators: tab, semicolon, comma (CSV quotes honoured) or spaces. "#" starts a comment.
 * - Coordinates are multiplied by `scale` (1 = metres).
 */
export function parsePointsTable(text: string, scale = 1): ParsedTable {
  const points: TablePoint[] = [];
  const errors: string[] = [];
  const lines = text.split(/\r?\n/).map((raw, i) => ({ n: i + 1, line: raw.replace(/^﻿/, '').replace(/#.*/, '').trim() }));
  const filled = lines.filter((l) => l.line);
  if (!filled.length) return { points, errors, columns: null };
  const sep = detectSeparator(filled[0].line);
  let columns: (Role | null)[] | null = null;
  let body = filled;
  const first = splitLine(filled[0].line, sep);
  if (first.every((c) => !Number.isFinite(toNumber(c, sep))) && /[a-z]/i.test(filled[0].line)) {
    // a header: by name when it names x, y and z, else skipped
    const roles = first.map(roleOf);
    if ((['x', 'y', 'z'] as Role[]).every((r) => roles.includes(r))) columns = roles;
    body = filled.slice(1);
  }
  const col = (r: Role) => (columns ? columns.indexOf(r) : -1);
  for (const { n, line } of body) {
    const cells = splitLine(line, sep);
    const nums = cells.map((c) => toNumber(c, sep));
    let name: string | undefined;
    let group: string | undefined;
    let xyz: number[];
    if (columns) {
      xyz = [nums[col('x')], nums[col('y')], nums[col('z')]];
      name = col('name') >= 0 ? cells[col('name')] || undefined : undefined;
      group = col('group') >= 0 ? cells[col('group')] || undefined : undefined;
    } else if (cells.length >= 4 && !Number.isFinite(nums[0])) {
      name = cells[0] || undefined;
      xyz = nums.slice(1, 4);
    } else {
      xyz = nums.slice(0, 3);
      if (cells.length >= 4) name = cells.slice(3).filter(Boolean).join(sep === null ? ' ' : ', ') || undefined;
    }
    if (xyz.length < 3 || xyz.some((v) => v === undefined || !Number.isFinite(v))) {
      errors.push(`Line ${n}: “${line}” has no x, y, z numbers.`);
      continue;
    }
    points.push({ name, group, position: [xyz[0] * scale, xyz[1] * scale, xyz[2] * scale] });
  }
  return { points, errors, columns: columns ? columns.filter((r): r is Role => r !== null) : null };
}

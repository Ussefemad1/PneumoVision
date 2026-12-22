import { EHR_VARIABLES, EHR_WINDOW_HOURS, parseEhrCsv } from '@pneumovision/shared';
import { describe, expect, it } from 'vitest';

import { csvTemplate } from './CsvTemplateLink.jsx';

describe('vitals CSV template', () => {
  it('parses with the upload parser: every column known, no row errors', () => {
    const parsed = parseEhrCsv(csvTemplate());
    expect(parsed.headerError).toBeNull();
    expect(parsed.rows.every((r) => r.errors.length === 0)).toBe(true);
  });

  it('names all 17 variables and covers the whole window', () => {
    const [header, ...rows] = csvTemplate().trim().split('\n');
    expect(header!.split(',').length).toBe(EHR_VARIABLES.length + 1);
    expect(rows).toHaveLength(EHR_WINDOW_HOURS);
    expect(rows.at(-1)!.startsWith('0,')).toBe(true);
  });

  it('fills in to a valid row', () => {
    const lines = csvTemplate().trim().split('\n');
    const header = lines[0]!.split(',');
    const hr = header.indexOf('Heart Rate');
    const cells = lines.at(-1)!.split(',');
    cells[hr] = '92';
    const parsed = parseEhrCsv([lines[0], cells.join(',')].join('\n'));
    expect(parsed.rows[0]!.errors).toEqual([]);
    expect(parsed.rows[0]!.values).toMatchObject({ 'Heart Rate': 92 });
  });
});

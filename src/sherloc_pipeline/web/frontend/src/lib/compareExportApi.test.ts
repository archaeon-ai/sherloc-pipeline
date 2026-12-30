import { afterEach, expect, it, vi } from 'vitest';
import { downloadComparison, proofComparison } from './api';
import type { ExportRequest } from './compareTypes';
import { clearSessionState, sessionRequests } from './stores';

vi.mock('./auth', () => ({
  bootstrapAuthReady: Promise.resolve(null),
  getSession: () => ({ mode: 'dev' }),
}));

const body={revision:3,rows:[],outputs:[{format:'pdf'}],display:{}} as unknown as ExportRequest;

afterEach(() => {
  clearSessionState();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

it('posts the requested vector output and proof digest and refuses a non-archive response',async () => {
  const transport=vi.fn().mockResolvedValue(new Response('No archive',{status:200}));
  vi.stubGlobal('fetch',transport);
  await expect(downloadComparison(body,'proof',new AbortController().signal)).rejects.toMatchObject({status:502});
  expect(JSON.parse(transport.mock.calls[0][1].body)).toEqual({...body,mode:'download',expected_proof_digest:'proof'});
});

it('cancels a comparison in its retry interval without waiting or starting another computation',async () => {
  vi.useFakeTimers();
  const transport=vi.fn().mockResolvedValue(new Response('{}',{status:429,headers:{'Retry-After':'60'}}));
  vi.stubGlobal('fetch',transport);
  const controller=new AbortController();
  const reply=expect(proofComparison(body,controller.signal)).rejects.toMatchObject({name:'AbortError'});
  await vi.advanceTimersByTimeAsync(10);
  controller.abort();
  await reply;
  expect(transport).toHaveBeenCalledOnce();
  expect(sessionRequests.size).toBe(0);
});

// An archive of stored entries of four zero bytes: local headers with data, directory, end record.
function archive(names: string[]) {
  const crc = 0x2144df1c;
  const bytes: number[] = [];
  const put = (value: number, size: number) => {
    for (let i = 0; i < size; i += 1) bytes.push((value >>> (8 * i)) & 255);
  };
  const text = (value: string) => bytes.push(...new TextEncoder().encode(value));
  const offsets = names.map((name) => {
    const at = bytes.length;
    put(0x04034b50, 4); put(20, 2); put(0, 8); put(crc, 4); put(4, 4); put(4, 4); put(name.length, 2); put(0, 2); text(name);
    put(0, 4);
    return at;
  });
  const start = bytes.length;
  names.forEach((name, i) => {
    put(0x02014b50, 4); put(20, 2); put(20, 2); put(0, 8); put(crc, 4); put(4, 4); put(4, 4); put(name.length, 2); put(0, 12);
    put(offsets[i], 4); text(name);
  });
  const length = bytes.length - start;
  put(0x06054b50, 4); put(0, 4); put(names.length, 2); put(names.length, 2);
  put(length, 4); put(start, 4); put(0, 2);
  return new Uint8Array(bytes);
}

const names = ['spectra.csv', 'metadata.json', 'figure.pdf'];

// The same archive after its directory start is known: `change` returns the damaged bytes.
function damaged(change: (data: Uint8Array<ArrayBuffer>, start: number) => Uint8Array<ArrayBuffer>) {
  const data = archive(names);
  return change(data, new DataView(data.buffer).getUint32(data.length - 6, true));
}

function answer(data: Uint8Array<ArrayBuffer>, status = 200, headers: Record<string, string> = {}) {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(data, {
    status, headers: { 'Content-Type': 'application/zip', ...headers },
  })));
  return downloadComparison(body, 'proof', new AbortController().signal);
}

it('accepts a whole archive that holds the data files and each requested figure', async () => {
  const data = archive(names);
  expect((await answer(data, 200, { 'Content-Length': String(data.length) })).size).toBe(data.length);
  expect((await answer(data)).size).toBe(data.length);
});

it.each([
  ['partial content', () => answer(archive(names), 206)],
  ['bytes that are no archive', () => answer(new Uint8Array(64).fill(7))],
  ['a truncated archive', () => answer(archive(names).slice(0, -5))],
  ['an archive with a gap', () => answer(archive(names).slice(40))],
  ['fewer bytes than announced', () => answer(archive(names), 200, { 'Content-Length': '999999' })],
  ['no requested figure', () => answer(archive(names.slice(0, 2)))],
  ['no metadata', () => answer(archive(['spectra.csv', 'figure.pdf']))],
  ['two names that read like three', () => answer(archive(['figure.pdf/metadata.json', 'spectra.csv']))],
  ['a directory without the headers it points to', () => answer(damaged((data, start) => data.fill(0, 0, start)))],
  ['a directory without any entry in the file', () => answer(damaged((data, start) => {
    const rest = data.slice(start);
    new DataView(rest.buffer).setUint32(rest.length - 6, 0, true);
    return rest;
  }))],
  ['a figure without its bytes that only the directory admits', () => answer(damaged((data, start) => {
    const rest = new Uint8Array([...data.slice(0, start - 4), ...data.slice(start)]);
    const view = new DataView(rest.buffer);
    view.setUint32(rest.length - 6, start - 4, true);
    // The figure is the last entry of the directory.
    view.setUint32(rest.length - 22 - (46 + 'figure.pdf'.length) + 20, 0, true);
    return rest;
  }))],
  ['a figure that is empty once decompressed', () => answer(damaged((data) => {
    const view = new DataView(data.buffer);
    const last = data.length - 22 - (46 + 'figure.pdf'.length);
    view.setUint32(last + 24, 0, true);
    view.setUint32(view.getUint32(last + 42, true) + 22, 0, true);
    return data;
  }))],
  ['an entry with fewer bytes than its directory states', () => answer(damaged((data, start) => {
    const rest = new Uint8Array([...data.slice(0, start - 2), ...data.slice(start)]);
    new DataView(rest.buffer).setUint32(rest.length - 6, start - 2, true);
    return rest;
  }))],
])('refuses %s', async (_, download) => {
  await expect(download()).rejects.toMatchObject({ status: 502, errorClass: 'incomplete_export' });
});

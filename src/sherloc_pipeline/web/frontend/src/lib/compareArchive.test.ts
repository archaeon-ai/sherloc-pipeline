// @vitest-environment node
import { expect, it } from 'vitest';
import { readComparisonFile } from './compareArchive';

const metadata = { schema_version:'sherloc-comparison/1', note:'invented '.repeat(50) };
const bytes = (value:string) => new Uint8Array(new TextEncoder().encode(value));

function crc32(data:Uint8Array) {
  let crc = 0xffffffff;
  for (const byte of data) {
    crc ^= byte;
    for (let k = 0; k < 8; k++) crc = (crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

// A little-endian ZIP record of the given length: [offset, width, value].
function record(length:number, ...fields:[number,2|4,number][]) {
  const view = new DataView(new ArrayBuffer(length));
  for (const [at,width,value] of fields) {
    if (width === 2) view.setUint16(at,value,true);
    else view.setUint32(at,value,true);
  }
  return new Uint8Array(view.buffer);
}

async function deflate(data:Uint8Array<ArrayBuffer>) {
  const stream = new Blob([data]).stream().pipeThrough(new CompressionStream('deflate-raw'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

// A ZIP of invented entries, written the way the reader expects to find them.
async function archive(method: 0 | 8, lie: { crc?: number; size?: number } = {}) {
  const locals: Uint8Array<ArrayBuffer>[] = [];
  const directory: Uint8Array<ArrayBuffer>[] = [];
  let offset = 0;
  let length = 0;
  for (const [name,text] of [['metadata.json',JSON.stringify(metadata)],['spectra.csv','x,y\n1,2\n'],['figure.svg','<svg/>']]) {
    const data = bytes(text);
    const stored: Uint8Array<ArrayBuffer> = method === 8 ? await deflate(data) : data;
    const wrong = name === 'metadata.json' ? lie : {};
    const crc = wrong.crc ?? crc32(data);
    const size = wrong.size ?? data.length;
    locals.push(record(30,[0,4,0x04034b50],[8,2,method],[14,4,crc],[18,4,stored.length],[22,4,size],
      [26,2,name.length]),bytes(name),stored);
    directory.push(record(46,[0,4,0x02014b50],[10,2,method],[16,4,crc],[20,4,stored.length],[24,4,size],
      [28,2,name.length],[42,4,offset]),bytes(name));
    offset += 30 + name.length + stored.length;
    length += 46 + name.length;
  }
  const end = record(22,[0,4,0x06054b50],[8,2,3],[10,2,3],[12,4,length],[16,4,offset]);
  return new Blob([...locals,...directory,end]);
}

const open = (file: Blob) => readComparisonFile(file,new AbortController().signal);

it.each([['stored',0],['deflated',8]] as const)('reads the metadata of a %s archive', async (_,method) => {
  await expect(open(await archive(method))).resolves.toEqual(metadata);
});

it.each([
  ['a wrong CRC',{ crc:1 }],
  ['more bytes than declared',{ size:10 }],
  ['fewer bytes than declared',{ size:100_000 }],
])('refuses an entry with %s', async (_,lie) => {
  for (const method of [0,8] as const) {
    await expect(open(await archive(method,lie))).rejects.toThrow(/metadata.json/);
  }
});

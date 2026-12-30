// The comparison archive contains at most five figures and two data files.
// Inspect only its directory and metadata.json. Never extract member paths.
const limit = 256 * 1024 * 1024;
const decoder = new TextDecoder('utf-8', { fatal: true });

function requireEntry(valid: boolean) {
  if (!valid) throw new Error('Choose metadata.json or the original comparison ZIP.');
}

async function bytes(file: Blob, offset: number, length: number) {
  requireEntry(offset >= 0 && length >= 0 && offset + length <= file.size);
  const part = file.slice(offset, offset+length);
  const buffer = part.arrayBuffer ? await part.arrayBuffer() : await new Promise<ArrayBuffer>((resolve,reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(reader.error);
    reader.onload = () => resolve(reader.result as ArrayBuffer);
    reader.readAsArrayBuffer(part);
  });
  return new DataView(buffer);
}

type Entry = { offset:number; method:number; compressed:number; size:number; crc:number };

async function metadataEntry(file: Blob) {
  const end = await bytes(file,file.size-22,22);
  requireEntry(end.getUint32(0,true) === 0x06054b50 && end.getUint32(4,true) === 0 && end.getUint16(20,true) === 0);
  const count = end.getUint16(10,true);
  const length = end.getUint32(12,true);
  const start = end.getUint32(16,true);
  requireEntry(count >= 3 && count <= 7 && count === end.getUint16(8,true) && length <= 4096
    && start+length === file.size-22);
  const directory = await bytes(file,start,length);
  const names = new Set<string>();
  let selected: Entry | undefined;
  let pos = 0;
  let total = 0;
  for (let i = 0; i < count; i++) {
    requireEntry(pos+46 <= length && directory.getUint32(pos,true) === 0x02014b50);
    const method = directory.getUint16(pos+10,true);
    const nameLength = directory.getUint16(pos+28,true);
    const size = directory.getUint32(pos+24,true);
    total += size;
    requireEntry((method === 8 || method === 0) && !(directory.getUint16(pos+8,true) & 1)
      && total <= limit && pos + 46 + nameLength <= length);
    const name = decoder.decode(new Uint8Array(directory.buffer,pos+46,nameLength));
    requireEntry(!names.has(name) && /^(metadata\.json|spectra\.csv|figure\.(png|pdf|svg|eps|tiff))$/.test(name));
    names.add(name);
    if (name === 'metadata.json') {
      selected = {
        method, size, compressed:directory.getUint32(pos+20,true),
        crc:directory.getUint32(pos+16,true), offset:directory.getUint32(pos+42,true),
      };
    }
    pos += 46 + nameLength + directory.getUint16(pos+30,true) + directory.getUint16(pos+32,true);
  }
  requireEntry(pos === length && names.has('spectra.csv') && !!selected);
  const entry = selected!;
  const local = await bytes(file,entry.offset,30);
  requireEntry(local.getUint32(0,true) === 0x04034b50 && !(local.getUint16(6,true) & 1)
    && local.getUint16(8,true) === entry.method && local.getUint16(26,true) === 13);
  const name = await bytes(file,entry.offset+30,13);
  requireEntry(decoder.decode(name) === 'metadata.json');
  const offset = entry.offset + 43 + local.getUint16(28,true);
  requireEntry(offset + entry.compressed <= start);
  return { ...entry, offset };
}

// ZIP CRC checks the selected entry for accidental damage. All scientific
// inputs are still resolved afresh using the current account.
function checksum(data: Uint8Array) {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let value = i;
    for (let k = 0; k < 8; k++) value = (value >>> 1) ^ (value & 1 ? 0xedb88320 : 0);
    table[i] = value;
  }
  let crc = 0xffffffff;
  for (const byte of data) crc = table[(crc ^ byte) & 255] ^ (crc >>> 8);
  return (crc ^ 0xffffffff) >>> 0;
}

export async function readComparisonFile(file: Blob, signal: AbortSignal): Promise<unknown> {
  signal.throwIfAborted();
  if (file.size > limit+1024*1024) throw new Error('Comparison files exceed 256 MiB.');
  const header = await bytes(file,0,4);
  if (header.getUint32(0,true) !== 0x04034b50) {
    requireEntry(file.size <= limit);
    const body = await bytes(file,0,file.size);
    signal.throwIfAborted();
    return JSON.parse(decoder.decode(body));
  }
  const entry = await metadataEntry(file);
  signal.throwIfAborted();
  const part = file.slice(entry.offset,entry.offset+entry.compressed);
  let stream = part.stream();
  if (entry.method === 8) {
    try {
      stream = stream.pipeThrough(new DecompressionStream('deflate-raw'));
    } catch {
      throw new Error('Extract metadata.json and open it here.');
    }
  }
  const reader = stream.getReader();
  const data = new Uint8Array(entry.size);
  let cursor = 0;
  try {
    while (true) {
      signal.throwIfAborted();
      const { value, done } = await reader.read();
      if (done) break;
      requireEntry(cursor+value.length <= data.length);
      data.set(value,cursor);
      cursor+=value.length;
    }
  } finally {
    await reader.cancel();
  }
  signal.throwIfAborted();
  requireEntry(cursor === entry.size && checksum(data) === entry.crc);
  return JSON.parse(decoder.decode(data));
}

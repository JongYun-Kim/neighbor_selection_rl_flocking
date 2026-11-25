// Decode exact stored simulation steps; there is no temporal interpolation.
function decodeTrajectorySeries(buffer) {
  const bytes = new DataView(buffer);
  if (bytes.byteLength < 16 || bytes.getUint32(0, true) !== 0x314a5254) throw new Error('궤적 형식이 올바르지 않습니다.');
  const frames = bytes.getUint32(4, true), agents = bytes.getUint32(8, true), millis = bytes.getUint32(12, true);
  if (frames !== 6001 || agents !== 20 || millis !== 100 || bytes.byteLength !== 16 + frames * (agents * 16 + 20)) throw new Error('궤적 기록 길이가 올바르지 않습니다.');
  let offset = 16;
  const steps = Array.from({length: frames}, (_, i) => i);
  const positions = [], headings = [], neighbors = [], phi = [], band = [], components = [], conditions = [];
  const xy = new Float64Array(agents * 2), angles = new Float64Array(agents);
  for (let t = 0; t < frames; t++) {
    const frame = [];
    for (let j = 0; j < agents; j++) {
      xy[j * 2] += bytes.getInt32(offset, true); offset += 4;
      xy[j * 2 + 1] += bytes.getInt32(offset, true); offset += 4;
      frame.push([xy[j * 2] / 1000, xy[j * 2 + 1] / 1000]);
    }
    positions.push(frame);
  }
  for (let t = 0; t < frames; t++) {
    const frame = [];
    for (let j = 0; j < agents; j++) {
      angles[j] += bytes.getInt32(offset, true); offset += 4;
      frame.push(angles[j] / 100000);
    }
    headings.push(frame);
  }
  for (let t = 0; t < frames; t++) {
    const frame = [];
    for (let j = 0; j < agents; j++) { frame.push(bytes.getUint32(offset, true)); offset += 4; }
    neighbors.push(frame);
  }
  for (let t = 0; t < frames; t++) { phi.push(bytes.getFloat64(offset, true)); offset += 8; }
  for (let t = 0; t < frames; t++) { const value = bytes.getFloat64(offset, true); band.push(Number.isFinite(value) ? value : null); offset += 8; }
  for (let t = 0; t < frames; t++) components.push(bytes.getUint8(offset++));
  for (let t = 0; t < frames; t++) conditions.push([bytes.getUint8(offset++), bytes.getUint8(offset++), bytes.getUint8(offset++)]);
  return {steps, positions, headings, neighbors, phi, band, components, conditions};
}

async function loadTrajectorySeries(id) {
  const encoded = document.getElementById('trajectory-series-' + id);
  if (!encoded) throw new Error('선택한 사례의 궤적 기록을 찾을 수 없습니다.');
  if (typeof DecompressionStream !== 'function') throw new Error('궤적을 보려면 gzip 압축 해제를 지원하는 최신 브라우저가 필요합니다.');
  const bytes = Uint8Array.from(atob(encoded.textContent.trim()), c => c.charCodeAt(0));
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return decodeTrajectorySeries(await new Response(stream).arrayBuffer());
}

function decodeTrajectoryExplanation(buffer, metadata) {
  if (buffer.byteLength !== metadata.uncompressed_bytes) throw new Error('선택 근거 기록 길이가 올바르지 않습니다.');
  const source = new Uint8Array(buffer), result = {};
  for (const field of metadata.fields) {
    const count = field.shape.reduce((a, b) => a * b, 1), size = field.dtype === 'f8' ? 8 : 1;
    if (field.nbytes !== count * size || field.offset + field.nbytes > source.length) throw new Error('선택 근거 필드가 올바르지 않습니다.');
    const decoded = new Uint8Array(field.nbytes);
    if (field.encoding === 'xor_time_byte_shuffle') {
      if (size !== 8) throw new Error('지원하지 않는 선택 근거 인코딩입니다.');
      for (let byte = 0; byte < 8; byte++) for (let value = 0; value < count; value++) decoded[value * 8 + byte] = source[field.offset + byte * count + value];
      const words = new Uint32Array(decoded.buffer), stride = field.shape.slice(1).reduce((a, b) => a * b, 1) * 2;
      for (let k = stride; k < words.length; k++) words[k] ^= words[k - stride];
    } else if (field.encoding === 'plain') decoded.set(source.subarray(field.offset, field.offset + field.nbytes));
    else throw new Error('지원하지 않는 선택 근거 인코딩입니다.');
    result[field.name] = field.dtype === 'f8' ? new Float64Array(decoded.buffer) : field.dtype === 'i1' ? new Int8Array(decoded.buffer) : new Uint8Array(decoded.buffer);
  }
  return result;
}

async function loadTrajectoryExplanation(id) {
  const manifestNode = document.getElementById('trajectory-explanation-data');
  if (!manifestNode) throw new Error('선택 근거 목록을 찾을 수 없습니다.');
  const metadata = JSON.parse(manifestNode.textContent).cases[id];
  if (!metadata) return null;
  const encoded = document.getElementById('trajectory-explanation-' + id);
  if (!encoded) throw new Error('현재 사례의 선택 근거 기록을 찾을 수 없습니다.');
  const bytes = Uint8Array.from(atob(encoded.textContent.trim()), c => c.charCodeAt(0));
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return decodeTrajectoryExplanation(await new Response(stream).arrayBuffer(), metadata);
}

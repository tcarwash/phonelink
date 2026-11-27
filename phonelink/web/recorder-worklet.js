/* Local uncompressed PCM recorder. Send ~85ms chunks instead of a message
 * for every 128-sample audio quantum. The explicit stop handshake flushes
 * the trailing partial chunk before main-thread WAV encoding.
 */
const CHUNK_SAMPLES = 4096;
class PhonelinkRecorder extends AudioWorkletProcessor {
  constructor() {
    super();
    this.active = true;
    this.buffer = new Float32Array(CHUNK_SAMPLES);
    this.used = 0;
    this.port.onmessage = (event) => {
      if (event.data && event.data.action === "stop") {
        this.flush();
        this.active = false;
        this.port.postMessage({type: "stopped"});
      }
    };
  }
  flush() {
    if (this.used > 0) {
      const chunk = this.buffer.slice(0, this.used);
      this.port.postMessage({type: "audio", samples: chunk}, [chunk.buffer]);
      this.used = 0;
    }
  }
  process(inputs, outputs) {
    const audio = inputs[0];
    if (this.active && audio && audio.length && audio[0].length) {
      const source = audio[0];
      for (let offset = 0; offset < source.length;) {
        const count = Math.min(source.length-offset, CHUNK_SAMPLES-this.used);
        this.buffer.set(source.subarray(offset, offset+count), this.used);
        this.used += count;
        offset += count;
        if (this.used === CHUNK_SAMPLES) {
          const chunk = this.buffer;
          this.port.postMessage({type: "audio", samples: chunk}, [chunk.buffer]);
          this.buffer = new Float32Array(CHUNK_SAMPLES);
          this.used = 0;
        }
      }
    }
    // Always silent to speakers; this connection only keeps processor alive.
    for (const output of outputs) for (const channel of output) channel.fill(0);
    return this.active;
  }
}
registerProcessor("phonelink-recorder", PhonelinkRecorder);

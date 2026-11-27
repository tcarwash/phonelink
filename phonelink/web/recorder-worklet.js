/* Lossless capture of the browser's mono Float32 audio stream.
 * No voice preprocessing. Input is routed to a silent output to keep the
 * AudioWorklet alive without feedback to the user's speakers.
 */
class PhonelinkRecorder extends AudioWorkletProcessor {
  constructor() {
    super();
    this.active = true;
    this.port.onmessage = (event) => {
      if (event.data && event.data.action === "stop") this.active = false;
    };
  }
  process(inputs, outputs) {
    const audio = inputs[0];
    if (this.active && audio && audio.length && audio[0].length) {
      const chunk = Float32Array.from(audio[0]);
      this.port.postMessage({type: "audio", samples: chunk}, [chunk.buffer]);
    }
    for (const output of outputs) {
      for (const channel of output) channel.fill(0);
    }
    return this.active;
  }
}
registerProcessor("phonelink-recorder", PhonelinkRecorder);

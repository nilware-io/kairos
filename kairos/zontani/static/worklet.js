// SPDX-License-Identifier: MIT
//
// Capture worklet: forwards every 128-sample render quantum of the first
// input channel to the main thread. No processing, no buffering, no storage.
// If the input carries no channel (e.g. the source is momentarily silent or
// disconnected) a quantum of zeros is posted, so the stream stays continuous.

class KairosCapture extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs[0];
    let block;
    if (input && input.length > 0 && input[0]) {
      block = new Float32Array(input[0]); // copy: the engine reuses its buffers
    } else {
      block = new Float32Array(128);
    }
    this.port.postMessage(block, [block.buffer]);
    return true;
  }
}

registerProcessor('kairos-capture', KairosCapture);

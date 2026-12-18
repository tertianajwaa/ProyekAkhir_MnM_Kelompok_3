import { RawFrame, SerialInfoGyro } from '../types/signa';

export interface SerialPortLike {
  open(options: { baudRate: number }): Promise<void>;
  close(): Promise<void>;
  readable: ReadableStream<Uint8Array> | null;
  writable: WritableStream<Uint8Array> | null;
}

export interface SerialCallbacks {
  onFrame: (frame: RawFrame) => void;
  onGyroReply: (reply: SerialInfoGyro) => void;
  onReady: (mpuDetected: boolean) => void;
  onUnexpectedDisconnect: () => void;
}

export function isWebSerialSupported(): boolean {
  return typeof navigator !== 'undefined' && 'serial' in navigator;
}

export class SerialConnectionManager {
  private port: SerialPortLike | null = null;
  private reader: ReadableStreamDefaultReader<string> | null = null;
  private active = false;

  get isConnected(): boolean {
    return this.active && this.port !== null;
  }

  get currentPort(): SerialPortLike | null {
    return this.port;
  }

  async connect(callbacks: SerialCallbacks): Promise<'connected' | 'cancelled' | 'unsupported' | 'busy'> {
    if (!isWebSerialSupported()) return 'unsupported';
    const serialApi = (navigator as unknown as {
      serial: {
        requestPort: () => Promise<SerialPortLike>;
        addEventListener: (ev: string, fn: (e: { target: unknown }) => void) => void;
      };
    }).serial;

    let port: SerialPortLike;
    try {
      port = await serialApi.requestPort();
    } catch {
      return 'cancelled';
    }

    try {
      await port.open({ baudRate: 115200 });
    } catch {
      return 'busy';
    }

    await this.disconnect();
    this.port = port;
    this.active = true;
    this.readLoop(port, callbacks);
    return 'connected';
  }

  async sendZeroGyroCommand(): Promise<void> {
    if (!this.port || !this.port.writable) {
      throw new Error('Sambungan perangkat belum siap. Putuskan lalu hubungkan kembali.');
    }
    const writer = this.port.writable.getWriter();
    try {
      await writer.write(new TextEncoder().encode('G'));
    } finally {
      writer.releaseLock();
    }
  }

  async disconnect(): Promise<void> {
    this.active = false;
    if (this.reader) {
      const r = this.reader;
      this.reader = null;
      try {
        await r.cancel();
      } catch {
        /* ignore */
      }
    }
    this.port = null;
  }

  private async readLoop(port: SerialPortLike, callbacks: SerialCallbacks): Promise<void> {
    if (!port.readable) return;
    const decoder = new TextDecoderStream();
    const pipeDone = port.readable.pipeTo(decoder.writable as unknown as WritableStream<Uint8Array>).catch(() => {});
    const reader = decoder.readable.getReader();
    this.reader = reader;
    let remainder = '';

    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        remainder += value;
        let idx: number;
        while ((idx = remainder.indexOf('\n')) >= 0) {
          const line = remainder.slice(0, idx).trim();
          remainder = remainder.slice(idx + 1);
          this.parseLine(line, callbacks);
        }
        if (remainder.length > 4000) remainder = '';
      }
    } catch {
      /* disconnected */
    } finally {
      try {
        reader.releaseLock();
      } catch {
        /* ignore */
      }
    }

    await pipeDone;
    try {
      await port.close();
    } catch {
      /* ignore */
    }

    if (this.active && this.port === port) {
      this.active = false;
      this.port = null;
      callbacks.onUnexpectedDisconnect();
    }
  }

  private parseLine(line: string, callbacks: SerialCallbacks): void {
    if (!line.startsWith('{')) return;
    let d: Record<string, unknown>;
    try {
      d = JSON.parse(line);
    } catch {
      return;
    }

    if (Array.isArray(d.l) && d.l.length === 5) {
      const qArr = Array.isArray(d.q) && d.q.length === 4 ? (d.q.map(Number) as [number, number, number, number]) : null;
      const aArr = Array.isArray(d.a) && d.a.length === 3 ? (d.a.map(Number) as [number, number, number]) : null;
      callbacks.onFrame({
        raw: d.l.map(Number),
        r: Number(d.r) || 0,
        p: Number(d.p) || 0,
        g: Number(d.g) || 0,
        mpu: d.m === 1,
        q: qArr,
        a: aArr,
      });
    } else if (d.info === 'gyro') {
      callbacks.onGyroReply(d as unknown as SerialInfoGyro);
    } else if (d.info === 'siap') {
      callbacks.onReady(Boolean(d.mpu));
    }
  }
}

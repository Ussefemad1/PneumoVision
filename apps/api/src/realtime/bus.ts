import type { Server as SocketServer } from 'socket.io';

import { StayModel, type AlertDoc, type PredictionDoc } from '../db/models.js';

/**
 * Realtime fan-out.
 *
 * Rooms mirror the eventual design: `stay:<id>` for everything about one
 * patient, `ward:<name>` for the dashboard. Events carry only what the UI
 * needs to update — never note text or demographics.
 */
export interface RealtimeBus {
  predictionStatus(prediction: PredictionDoc, status: string): void;
  alertCreated(alert: AlertDoc): void;
  alertUpdated(alert: AlertDoc): void;
  vitalsAppended(stayId: string, point: { ts: string; values: Record<string, unknown> }): void;
  simulationStatus(stayId: string, status: unknown): void;
  /** An ICU Replay score: shown on the replay screen only, never saved. */
  replayScore(
    stayId: string,
    score: { task: string; cutoffTime: string; probability: number },
  ): void;
}

export function stayRoom(stayId: string): string {
  return `stay:${stayId}`;
}

export function wardRoom(ward: string): string {
  return `ward:${ward}`;
}

/** Every socket joins its own user's room on connect. */
export function userRoom(userId: string): string {
  return `user:${userId}`;
}

export class SocketBus implements RealtimeBus {
  constructor(private readonly io: SocketServer) {}

  predictionStatus(prediction: PredictionDoc, status: string): void {
    const stayId = String(prediction.stayId);
    const event = `prediction:${status}`;
    const payload = {
      predictionId: String(prediction._id),
      stayId,
      task: prediction.task,
      status,
      probability: prediction.result?.probability ?? null,
      cutoffTime: prediction.cutoffTime.toISOString(),
    };
    this.io.to(stayRoom(stayId)).emit(event, payload);
    // The requester's own room, so a page that does not know the stay yet
    // (the Analyze page, once predictions are queued) can follow the run.
    if (prediction.requestedBy) {
      this.io.to(userRoom(String(prediction.requestedBy))).emit(event, payload);
    }
  }

  alertCreated(alert: AlertDoc): void {
    this.toStayDoctor(alert, 'alert:new');
  }

  alertUpdated(alert: AlertDoc): void {
    this.toStayDoctor(alert, 'alert:updated');
  }

  /** Alerts go only to the doctor the stay is assigned to (and its stay room). */
  private toStayDoctor(alert: AlertDoc, event: string): void {
    const payload = this.serialiseAlert(alert);
    this.io.to(stayRoom(String(alert.stayId))).emit(event, payload);
    void StayModel.findById(alert.stayId)
      .select('doctorId')
      .lean()
      .then((stay) => {
        if (stay?.doctorId) this.io.to(userRoom(String(stay.doctorId))).emit(event, payload);
      })
      .catch(() => undefined);
  }

  vitalsAppended(stayId: string, point: { ts: string; values: Record<string, unknown> }): void {
    this.io.to(stayRoom(stayId)).emit('vitals:new', { stayId, ...point });
  }

  simulationStatus(stayId: string, status: unknown): void {
    this.io.to(stayRoom(stayId)).emit('simulation:status', status);
  }

  replayScore(
    stayId: string,
    score: { task: string; cutoffTime: string; probability: number },
  ): void {
    this.io.to(stayRoom(stayId)).emit('replay:score', { stayId, ...score });
  }

  private serialiseAlert(alert: AlertDoc) {
    return {
      id: String(alert._id),
      stayId: String(alert.stayId),
      task: alert.task,
      severity: alert.severity,
      rule: alert.rule,
      value: alert.value,
      status: alert.status,
      createdAt: alert.get('createdAt')?.toISOString?.() ?? new Date().toISOString(),
    };
  }
}

/** No-op bus for tests and any context without a socket server. */
export class NullBus implements RealtimeBus {
  predictionStatus(): void {}
  alertCreated(): void {}
  alertUpdated(): void {}
  vitalsAppended(): void {}
  simulationStatus(): void {}
  replayScore(): void {}
}

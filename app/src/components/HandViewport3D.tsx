import React, { useEffect, useRef } from 'react';
import { useSigna } from '../context/SignaContext';
import { Hand3DController } from '../engine/hand3d';
import { CalStepId } from '../types/signa';

interface HandViewport3DProps {
  className?: string;
  cameraZ?: number;
  targetY?: number;
  calStepOverride?: CalStepId | null;
  previewPoseOverride?: number[] | null;
}

export const HandViewport3D: React.FC<HandViewport3DProps> = ({
  className,
  cameraZ,
  targetY,
  calStepOverride = null,
  previewPoseOverride = null,
}) => {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const ctrlRef = useRef<Hand3DController | null>(null);

  const {
    source,
    view3DMode,
    showAxes,
    showTrackingNodes,
    previewPose,
    recognitionPulseAt,
    resetCameraNonce,
    getLive3DRefs,
  } = useSigna();

  const latestPropsRef = useRef({
    source,
    view3DMode,
    showAxes,
    showTrackingNodes,
    calStepOverride,
    previewPose: previewPoseOverride ?? previewPose,
    recognitionPulseAt,
  });
  latestPropsRef.current = {
    source,
    view3DMode,
    showAxes,
    showTrackingNodes,
    calStepOverride,
    previewPose: previewPoseOverride ?? previewPose,
    recognitionPulseAt,
  };

  useEffect(() => {
    const el = hostRef.current;
    if (!el) return;

    const controller = new Hand3DController(
      el,
      () => {
        const live = getLive3DRefs();
        const p = latestPropsRef.current;
        return {
          features: live.features,
          frame: live.frame,
          mpuAvailable: live.mpuAvailable,
          qMap: live.qMap,
          qRef: live.qRef,
          onInitQRef: live.setQRef,
          mode: p.view3DMode,
          showAxes: p.showAxes,
          showTrackingNodes: p.showTrackingNodes,
          calStep: p.calStepOverride,
          previewPose: p.previewPose,
          recognitionPulseAt: p.recognitionPulseAt,
          isLive: p.source !== null,
        };
      },
      { cameraZ, targetY }
    );
    ctrlRef.current = controller;

    return () => {
      controller.dispose();
      ctrlRef.current = null;
    };
  }, [cameraZ, targetY, getLive3DRefs]);

  useEffect(() => {
    if (resetCameraNonce > 0) {
      ctrlRef.current?.resetCamera();
    }
  }, [resetCameraNonce]);

  return <div ref={hostRef} className={className} aria-label="Visualisasi 3D tangan Signa HandSense" />;
};

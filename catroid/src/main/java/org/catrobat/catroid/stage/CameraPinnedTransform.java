package org.catrobat.catroid.stage;

/**
 * Keeps a sprite in camera-local space without discarding edits made by scripts.
 * Input transforms and output transforms use world coordinates, as before.
 */
final class CameraPinnedTransform {
    private double localX;
    private double localY;
    private float localRotation;
    private float localScaleX;
    private float localScaleY;

    private float cameraX;
    private float cameraY;
    private float cameraRotation;
    private float cameraZoom;
    private double cos = 1.0;
    private double sin;

    private float lastX;
    private float lastY;
    private float lastRotation;
    private float lastScaleX;
    private float lastScaleY;

    float x;
    float y;
    float rotation;
    float scaleX;
    float scaleY;

    CameraPinnedTransform(float x, float y, float rotation, float scaleX, float scaleY,
                          float cameraX, float cameraY, float cameraRotation, float cameraZoom) {
        setCamera(cameraX, cameraY, cameraRotation, cameraZoom);
        captureLocalPosition(x, y);
        localRotation = rotation - cameraRotation;
        localScaleX = scaleX / cameraZoom;
        localScaleY = scaleY / cameraZoom;
        setOutput(x, y, rotation, scaleX, scaleY);
        recordApplied(x, y, rotation, scaleX, scaleY);
    }

    void update(float actualX, float actualY, float actualRotation,
                float actualScaleX, float actualScaleY, float nextCameraX,
                float nextCameraY, float nextCameraRotation, float nextCameraZoom) {
        // Script edits are in the coordinate space of the previously displayed frame.
        if (actualX != lastX || actualY != lastY) {
            captureLocalPosition(actualX, actualY);
        }
        if (actualRotation != lastRotation) {
            localRotation = actualRotation - cameraRotation;
        }
        if (actualScaleX != lastScaleX) {
            localScaleX = actualScaleX / cameraZoom;
        }
        if (actualScaleY != lastScaleY) {
            localScaleY = actualScaleY / cameraZoom;
        }

        // Do not round-trip values when the camera has not moved.
        if (cameraX == nextCameraX && cameraY == nextCameraY
                && cameraRotation == nextCameraRotation && cameraZoom == nextCameraZoom) {
            setOutput(actualX, actualY, actualRotation, actualScaleX, actualScaleY);
            return;
        }

        setCamera(nextCameraX, nextCameraY, nextCameraRotation, nextCameraZoom);
        setOutput(
                (float) (cameraX + cameraZoom * (localX * cos - localY * sin)),
                (float) (cameraY + cameraZoom * (localX * sin + localY * cos)),
                localRotation + cameraRotation,
                localScaleX * cameraZoom,
                localScaleY * cameraZoom
        );
    }

    private void captureLocalPosition(float x, float y) {
        double dx = ((double) x - cameraX) / cameraZoom;
        double dy = ((double) y - cameraY) / cameraZoom;
        localX = dx * cos + dy * sin;
        localY = -dx * sin + dy * cos;
    }

    private void setCamera(float x, float y, float rotation, float zoom) {
        if (cameraRotation != rotation) {
            double radians = Math.toRadians(rotation);
            cos = Math.cos(radians);
            sin = Math.sin(radians);
        }
        cameraX = x;
        cameraY = y;
        cameraRotation = rotation;
        cameraZoom = zoom;
    }

    private void setOutput(float x, float y, float rotation, float scaleX, float scaleY) {
        this.x = x;
        this.y = y;
        this.rotation = rotation;
        this.scaleX = scaleX;
        this.scaleY = scaleY;
    }

    // Record the values actually applied to the actor, including any actor rounding.
    void recordApplied(float x, float y, float rotation, float scaleX, float scaleY) {
        lastX = x;
        lastY = y;
        lastRotation = rotation;
        lastScaleX = scaleX;
        lastScaleY = scaleY;
    }
}

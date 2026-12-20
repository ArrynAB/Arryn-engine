package org.catrobat.catroid.stage;

import org.junit.Test;

import static org.junit.Assert.assertEquals;

public class CameraPinnedTransformTest {
    private static final float EPSILON = 0.001f;

    @Test
    public void scriptedRotationIsNotResetWhenFollowingCamera() {
        CameraPinnedTransform transform = new CameraPinnedTransform(100, 50, 0, 1, 1, 0, 0, 0, 1);
        transform.update(100, 50, 65, 1, 1, 1000, -200, 0, 1);
        assertEquals(1100, transform.x, EPSILON);
        assertEquals(-150, transform.y, EPSILON);
        assertEquals(65, transform.rotation, EPSILON);
        remember(transform);
        transform.update(1100, -150, -20, 1, 1, -5000, 6000, 0, 1);
        assertEquals(-4900, transform.x, EPSILON);
        assertEquals(6050, transform.y, EPSILON);
        assertEquals(-20, transform.rotation, EPSILON);
    }

    @Test
    public void positionAndScaleEditsRemainCameraLocalAfterZoomAndRotation() {
        CameraPinnedTransform transform = new CameraPinnedTransform(100, 50, 0, 1, 1, 0, 0, 0, 1);
        transform.update(120, 80, 30, 1.5f, 0.5f, 1000, 500, 90, 2);
        assertEquals(840, transform.x, EPSILON);
        assertEquals(740, transform.y, EPSILON);
        assertEquals(120, transform.rotation, EPSILON);
        assertEquals(3, transform.scaleX, EPSILON);
        assertEquals(1, transform.scaleY, EPSILON);
        remember(transform);
        transform.update(840, 740, 150, 4, 1, 0, 0, 0, 1);
        assertEquals(120, transform.x, EPSILON);
        assertEquals(80, transform.y, EPSILON);
        assertEquals(60, transform.rotation, EPSILON);
        assertEquals(2, transform.scaleX, EPSILON);
        assertEquals(0.5f, transform.scaleY, EPSILON);
    }

    @Test
    public void stationaryCameraDoesNotOverwriteScriptedTransforms() {
        CameraPinnedTransform transform = new CameraPinnedTransform(100, 50, 0, 1, 1, 0, 0, 0, 1);
        transform.update(105, 52, 25, 2, 3, 0, 0, 0, 1);
        assertEquals(105, transform.x, 0f);
        assertEquals(52, transform.y, 0f);
        assertEquals(25, transform.rotation, 0f);
        assertEquals(2, transform.scaleX, 0f);
        assertEquals(3, transform.scaleY, 0f);
    }

    @Test
    public void cameraMotionDoesNotAccumulateDrift() {
        CameraPinnedTransform transform = new CameraPinnedTransform(100, 50, 45, 1, 1, 0, 0, 0, 1);
        for (int i = 1; i <= 300; i++) {
            transform.update(transform.x, transform.y, transform.rotation,
                    transform.scaleX, transform.scaleY, i * 1000f, i * -1500f, i % 360, 1.5f);
            remember(transform);
        }
        transform.update(transform.x, transform.y, transform.rotation,
                transform.scaleX, transform.scaleY, 0, 0, 0, 1);
        assertEquals(100, transform.x, EPSILON);
        assertEquals(50, transform.y, EPSILON);
        assertEquals(45, transform.rotation, EPSILON);
        assertEquals(1, transform.scaleX, EPSILON);
    }

    private static void remember(CameraPinnedTransform transform) {
        transform.recordApplied(transform.x, transform.y, transform.rotation,
                transform.scaleX, transform.scaleY);
    }
}

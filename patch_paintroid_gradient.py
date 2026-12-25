#!/usr/bin/env python3
"""Add Arryn's serializable gradient drawing command to the pinned Paintroid source.

This is the persistence/rendering foundation. The interactive tool UI is added in a
separate patch so the command format can be tested and reviewed independently.
"""
from pathlib import Path
import sys

root = Path(sys.argv[1] if len(sys.argv) > 1 else "external/Paintroid")
base = root / "Paintroid/src/main/java/org/catrobat/paintroid"

def edit(rel: str, old: str, new: str, count: int = 1) -> None:
    path = base / rel
    source = path.read_text(encoding="utf-8")
    found = source.count(old)
    if found != count:
        raise SystemExit(f"{path}: expected {count} occurrence(s), found {found}: {old[:120]!r}")
    path.write_text(source.replace(old, new, count), encoding="utf-8")

command = """package org.catrobat.paintroid.command.implementation

import android.graphics.Canvas
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.RadialGradient
import android.graphics.Shader
import org.catrobat.paintroid.command.Command
import org.catrobat.paintroid.contract.LayerContracts
import kotlin.math.hypot

/**
 * A fully replayable gradient operation. Only primitive parameters are stored,
 * so Android Shader instances never enter the project serializer.
 */
class GradientCommand(
    val startX: Float,
    val startY: Float,
    val endX: Float,
    val endY: Float,
    val startColor: Int,
    val endColor: Int,
    val opacity: Int,
    val radial: Boolean
) : Command {
    override fun run(canvas: Canvas, layerModel: LayerContracts.Model) {
        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            alpha = opacity.coerceIn(0, 255)
            shader = if (radial) {
                RadialGradient(
                    startX,
                    startY,
                    hypot((endX - startX).toDouble(), (endY - startY).toDouble())
                        .toFloat().coerceAtLeast(1f),
                    startColor,
                    endColor,
                    Shader.TileMode.CLAMP
                )
            } else {
                LinearGradient(
                    startX, startY, endX, endY,
                    startColor, endColor, Shader.TileMode.CLAMP
                )
            }
        }
        canvas.drawRect(0f, 0f, canvas.width.toFloat(), canvas.height.toFloat(), paint)
        paint.shader = null
    }

    override fun freeResources() = Unit
}
"""
serializer = """package org.catrobat.paintroid.command.serialization

import com.esotericsoftware.kryo.Kryo
import com.esotericsoftware.kryo.io.Input
import com.esotericsoftware.kryo.io.Output
import org.catrobat.paintroid.command.implementation.GradientCommand

/** Stores only primitive gradient parameters; Shader objects are recreated on replay. */
class GradientCommandSerializer(version: Int) : VersionSerializer<GradientCommand>(version) {
    override fun write(kryo: Kryo, output: Output, command: GradientCommand) {
        output.writeFloat(command.startX)
        output.writeFloat(command.startY)
        output.writeFloat(command.endX)
        output.writeFloat(command.endY)
        output.writeInt(command.startColor)
        output.writeInt(command.endColor)
        output.writeInt(command.opacity)
        output.writeBoolean(command.radial)
    }

    override fun read(kryo: Kryo, input: Input, type: Class<out GradientCommand>): GradientCommand =
        super.handleVersions(this, kryo, input, type)

    override fun readCurrentVersion(
        kryo: Kryo,
        input: Input,
        type: Class<out GradientCommand>
    ): GradientCommand = GradientCommand(
        input.readFloat(),
        input.readFloat(),
        input.readFloat(),
        input.readFloat(),
        input.readInt(),
        input.readInt(),
        input.readInt(),
        input.readBoolean()
    )
}
"""
(base / "command/implementation/GradientCommand.kt").write_text(command, encoding="utf-8")
(base / "command/serialization/GradientCommandSerializer.kt").write_text(serializer, encoding="utf-8")

serializer_file = base / "command/serialization/CommandSerializer.kt"
source = serializer_file.read_text(encoding="utf-8")
source = source.replace(
    "import org.catrobat.paintroid.command.implementation.GeometricFillCommand\n",
    "import org.catrobat.paintroid.command.implementation.GeometricFillCommand\n"
    "import org.catrobat.paintroid.command.implementation.GradientCommand\n"
)
source = source.replace(
    "const val CURRENT_IMAGE_VERSION = 2",
    "const val CURRENT_IMAGE_VERSION = 3"
)
old = "            put(LayerOpacityCommand::class.java, LayerOpacityCommandSerializer(version))\n"
new = old + "            // Append only: Kryo registration IDs of all existing project commands must stay stable.\n" + "            put(GradientCommand::class.java, GradientCommandSerializer(version))\n"
if source.count(old) != 1:
    raise SystemExit("CommandSerializer: could not locate unique final registration entry")
source = source.replace(old, new)
serializer_file.write_text(source, encoding="utf-8")
print("Arryn GradientCommand persistence foundation applied.")

package org.catrobat.catroid.content.actions

import com.badlogic.gdx.scenes.scene2d.actions.TemporalAction
import org.catrobat.catroid.content.Scope
import org.catrobat.catroid.formulaeditor.Formula
import org.catrobat.catroid.ml.MLBridge

class PtReshapeAction : TemporalAction() {
    var scope: Scope? = null
    var nameFormula: Formula? = null
    var shapeFormula: Formula? = null

    override fun update(percent: Float) {
        val name = nameFormula?.interpretString(scope) ?: ""
        val shapeStr = shapeFormula?.interpretString(scope) ?: ""

        val shapeIntArray = shapeStr.split(",")
            .map { part ->
                part.trim().toIntOrNull()?.takeIf { it > 0 || it == -1 } ?: run {
                    android.util.Log.w("PocketTensor", "Invalid tensor shape: $shapeStr")
                    return
                }
            }
            .toIntArray()

        if (name.isNotEmpty() && shapeIntArray.isNotEmpty()) {
            MLBridge.nativeReshape(name, shapeIntArray)
        }
    }
}

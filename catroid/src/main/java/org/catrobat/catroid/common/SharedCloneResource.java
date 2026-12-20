/*
 * Catroid: An on-device visual programming system for Android devices
 * Copyright (C) 2010-2023 The Catrobat Team
 * (<http://developer.catrobat.org/credits>)
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Affero General Public License as
 * published by the Free Software Foundation, either version 3 of the
 * License, or (at your option) any later version.
 *
 * An additional term exception under section 7 of the GNU Affero
 * General Public License, version 3, is available at
 * http://developer.catrobat.org/license_additional_term
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU Affero General Public License for more details.
 *
 * You should have received a copy of the GNU Affero General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
package org.catrobat.catroid.common;

import java.util.function.Consumer;
import java.util.function.Supplier;

/** Shares a lazily created resource until its last clone releases it. */
final class SharedCloneResource<T> {
    private final Consumer<T> dispose;
    private T value;
    private int references;

    SharedCloneResource(Consumer<T> dispose) {
        this.dispose = dispose;
    }

    synchronized T acquire(Supplier<T> create) {
        if (references == 0) {
            value = create.get();
        }
        references++;
        return value;
    }

    synchronized void release() {
        if (references == 0) {
            throw new IllegalStateException("Resource released without acquisition");
        }
        references--;
        if (references == 0) {
            T old = value;
            value = null;
            dispose.accept(old);
        }
    }
}

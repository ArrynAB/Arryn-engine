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

import org.junit.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertNotSame;

public class SharedCloneResourceTest {
    @Test
    public void clonesAllocateOneResourceAndLastReleaseDisposesIt() {
        List<Object> disposed = new ArrayList<>();
        SharedCloneResource<Object> group = new SharedCloneResource<>(disposed::add);
        AtomicInteger created = new AtomicInteger();
        Object first = group.acquire(() -> {
            created.incrementAndGet();
            return new Object();
        });
        for (int i = 0; i < 100; i++) {
            assertSame(first, group.acquire(() -> {
                created.incrementAndGet();
                return new Object();
            }));
        }
        assertEquals(1, created.get());
        for (int i = 0; i < 100; i++) {
            group.release();
        }
        assertEquals(0, disposed.size());
        group.release();
        assertEquals(1, disposed.size());
        assertSame(first, disposed.get(0));

        Object fresh = group.acquire(Object::new);
        assertNotSame(first, fresh);
        group.release();
        assertEquals(2, disposed.size());
    }
}

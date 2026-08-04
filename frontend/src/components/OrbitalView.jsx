import { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'

const EARTH_RADIUS_KM = 6378.137
const SCENE_SCALE = 1 / 6378.137

const CONJUNCTION = new THREE.Color(0xc4462f)
const RESOLVED = new THREE.Color(0x1f7a5a)
const SAFE_LINE = new THREE.Color(0x8a9c7e)

/**
 * The orbital view.
 *
 * Two orbits, a conjunction marker, and — when a burn is applied — the primary's
 * trajectory visibly lifting onto a new path while the marker transitions from
 * red to green.
 *
 * The manoeuvre is animated rather than swapped. A colour change alone tells the
 * viewer that something was decided; watching the track separate tells them
 * *what* was decided, which is the whole point of putting an orbital view on
 * screen instead of a table.
 *
 * Geometry is driven by the real assessment: the along-track displacement is
 * scaled from the solver's actual delta-v, so a bigger burn visibly opens a
 * bigger gap.
 */
export default function OrbitalView({
  manoeuvred = false,
  displacementKm = 0,
  timeToTcaDays = null,
  focusOnEncounter = false,
  className = '',
}) {
  const mountRef = useRef(null)
  const stateRef = useRef({})
  const [ready, setReady] = useState(false)

  // Keep the latest props readable from inside the render loop without
  // rebuilding the scene on every change.
  useEffect(() => {
    stateRef.current.manoeuvred = manoeuvred
    stateRef.current.displacementKm = displacementKm
    stateRef.current.focus = focusOnEncounter
  }, [manoeuvred, displacementKm, focusOnEncounter])

  useEffect(() => {
    const mount = mountRef.current
    if (!mount) return undefined

    const width = mount.clientWidth || 800
    const height = mount.clientHeight || 500

    const scene = new THREE.Scene()
    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 1000)
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true })
    renderer.setSize(width, height)
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    mount.appendChild(renderer.domElement)

    // --- Earth -------------------------------------------------------
    const earthGroup = new THREE.Group()
    scene.add(earthGroup)
    earthGroup.add(
      new THREE.Mesh(
        new THREE.SphereGeometry(1, 64, 64),
        new THREE.MeshStandardMaterial({ color: 0x2b3a2f, roughness: 0.92, metalness: 0.05 }),
      ),
    )
    earthGroup.add(
      new THREE.Mesh(
        new THREE.SphereGeometry(1.002, 32, 22),
        new THREE.MeshBasicMaterial({
          color: 0x6d7f63, wireframe: true, transparent: true, opacity: 0.2,
        }),
      ),
    )
    scene.add(
      new THREE.Mesh(
        new THREE.SphereGeometry(1.07, 48, 48),
        new THREE.MeshBasicMaterial({
          color: 0x9ab7c9, transparent: true, opacity: 0.1, side: THREE.BackSide,
        }),
      ),
    )

    scene.add(new THREE.AmbientLight(0xffffff, 0.55))
    const key = new THREE.DirectionalLight(0xfff3dd, 1.5)
    key.position.set(5, 3, 5)
    scene.add(key)
    const rim = new THREE.DirectionalLight(0x86a5ff, 0.5)
    rim.position.set(-4, -1, -3)
    scene.add(rim)

    // --- Orbits ------------------------------------------------------
    function ellipse(altitudeKm, inclinationDeg, raanDeg, samples = 512) {
      const radius = (EARTH_RADIUS_KM + altitudeKm) * SCENE_SCALE
      const inc = THREE.MathUtils.degToRad(inclinationDeg)
      const raan = THREE.MathUtils.degToRad(raanDeg)
      const points = []
      for (let i = 0; i <= samples; i += 1) {
        const theta = (i / samples) * Math.PI * 2
        const x = radius * Math.cos(theta)
        const y = radius * Math.sin(theta) * Math.cos(inc)
        const z = radius * Math.sin(theta) * Math.sin(inc)
        points.push(
          new THREE.Vector3(
            x * Math.cos(raan) - y * Math.sin(raan),
            z,
            x * Math.sin(raan) + y * Math.cos(raan),
          ),
        )
      }
      return points
    }

    const primaryPoints = ellipse(505, 51.6, 0)
    const secondaryPoints = ellipse(516, 74, 33)

    function line(points, color, opacity, width = 1) {
      const geometry = new THREE.BufferGeometry().setFromPoints(points)
      const object = new THREE.Line(
        geometry,
        new THREE.LineBasicMaterial({ color, transparent: true, opacity, linewidth: width }),
      )
      scene.add(object)
      return object
    }

    const primaryLine = line(primaryPoints, 0x1f7a5a, 0.9)
    const secondaryLine = line(secondaryPoints, 0xc4462f, 0.7)

    // The manoeuvred track. Its radial offset is set from the real delta-v each
    // frame, so the separation on screen tracks the burn actually solved.
    const manoeuvredGeometry = new THREE.BufferGeometry().setFromPoints(
      primaryPoints.map((p) => p.clone()),
    )
    const manoeuvredLine = new THREE.Line(
      manoeuvredGeometry,
      new THREE.LineDashedMaterial({
        color: 0x1f7a5a, dashSize: 0.05, gapSize: 0.035, transparent: true, opacity: 0,
      }),
    )
    manoeuvredLine.computeLineDistances()
    scene.add(manoeuvredLine)

    // --- Bodies and the conjunction ----------------------------------
    const primaryDot = new THREE.Mesh(
      new THREE.SphereGeometry(0.03, 20, 20),
      new THREE.MeshBasicMaterial({ color: 0xf6f1e6 }),
    )
    scene.add(primaryDot)

    const secondaryDot = new THREE.Mesh(
      new THREE.SphereGeometry(0.024, 16, 16),
      new THREE.MeshBasicMaterial({ color: 0xc4462f }),
    )
    scene.add(secondaryDot)

    const conjunctionIndex = Math.floor(primaryPoints.length * 0.34)
    const conjunctionAt = primaryPoints[conjunctionIndex].clone()

    const marker = new THREE.Mesh(
      new THREE.SphereGeometry(0.045, 24, 24),
      new THREE.MeshBasicMaterial({ color: 0xc4462f, transparent: true, opacity: 0.9 }),
    )
    marker.position.copy(conjunctionAt)
    scene.add(marker)

    const halo = new THREE.Mesh(
      new THREE.RingGeometry(0.065, 0.1, 48),
      new THREE.MeshBasicMaterial({
        color: 0xc4462f, transparent: true, opacity: 0.5, side: THREE.DoubleSide,
      }),
    )
    halo.position.copy(conjunctionAt)
    scene.add(halo)

    // --- Starfield ---------------------------------------------------
    const starCount = 1100
    const starPositions = new Float32Array(starCount * 3)
    for (let i = 0; i < starCount; i += 1) {
      const radius = 34 + Math.random() * 46
      const theta = Math.random() * Math.PI * 2
      const phi = Math.acos(2 * Math.random() - 1)
      starPositions[i * 3] = radius * Math.sin(phi) * Math.cos(theta)
      starPositions[i * 3 + 1] = radius * Math.cos(phi)
      starPositions[i * 3 + 2] = radius * Math.sin(phi) * Math.sin(theta)
    }
    const stars = new THREE.Points(
      new THREE.BufferGeometry().setAttribute(
        'position', new THREE.BufferAttribute(starPositions, 3),
      ),
      new THREE.PointsMaterial({ color: 0x8a8577, size: 0.11, transparent: true, opacity: 0.5 }),
    )
    scene.add(stars)

    // --- Interaction -------------------------------------------------
    let dragging = false
    let previous = { x: 0, y: 0 }
    let yaw = 0.4
    let pitch = 0.35
    let distance = 4.2
    // Camera targets, eased towards each frame.
    let targetYaw = yaw
    let targetPitch = pitch
    let targetDistance = distance
    let userControlled = false

    const onDown = (event) => {
      dragging = true
      userControlled = true
      previous = { x: event.clientX, y: event.clientY }
    }
    const onMove = (event) => {
      if (!dragging) return
      targetYaw += (event.clientX - previous.x) * 0.006
      targetPitch = THREE.MathUtils.clamp(
        targetPitch + (event.clientY - previous.y) * 0.004, -1.2, 1.2,
      )
      previous = { x: event.clientX, y: event.clientY }
    }
    const onUp = () => {
      dragging = false
    }
    const onWheel = (event) => {
      event.preventDefault()
      userControlled = true
      targetDistance = THREE.MathUtils.clamp(
        targetDistance + event.deltaY * 0.002, 1.9, 9,
      )
    }

    renderer.domElement.addEventListener('pointerdown', onDown)
    renderer.domElement.addEventListener('wheel', onWheel, { passive: false })
    window.addEventListener('pointermove', onMove)
    window.addEventListener('pointerup', onUp)

    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    let frame = 0
    let raf = 0
    let shift = 0 // eased 0 -> 1 as the burn is applied

    const render = () => {
      raf = requestAnimationFrame(render)
      frame += 1
      const { manoeuvred: burned, displacementKm: dispKm, focus } = stateRef.current

      // --- camera: ease toward the encounter when asked ---------------
      if (focus && !userControlled) {
        // Frame the conjunction: swing round to look along it and move in.
        targetYaw = Math.atan2(conjunctionAt.x, conjunctionAt.z) + 0.9
        targetPitch = 0.22
        targetDistance = 2.75
      } else if (!focus && !userControlled) {
        targetDistance = 4.2
        targetPitch = 0.35
      }
      if (!dragging && !userControlled && !reduceMotion) targetYaw += 0.0011

      // Critically damped-ish easing; noticeably smoother than a jump cut.
      yaw += (targetYaw - yaw) * 0.045
      pitch += (targetPitch - pitch) * 0.045
      distance += (targetDistance - distance) * 0.045

      camera.position.set(
        distance * Math.cos(pitch) * Math.sin(yaw),
        distance * Math.sin(pitch),
        distance * Math.cos(pitch) * Math.cos(yaw),
      )
      camera.lookAt(0, 0, 0)

      if (!reduceMotion) earthGroup.rotation.y += 0.0004

      // --- the burn: lift the track onto a new orbit ------------------
      const target = burned ? 1 : 0
      shift += (target - shift) * 0.045

      // A few metres of along-track displacement is invisible at this scale,
      // so the separation is exaggerated on a log-ish curve while staying
      // monotone in the real delta-v: a bigger burn is always a bigger gap.
      const magnitude = 0.006 + 0.05 * Math.log10(1 + Math.max(dispKm, 0) * 1000)
      const offset = 1 + shift * magnitude
      const position = manoeuvredGeometry.attributes.position
      for (let i = 0; i < primaryPoints.length; i += 1) {
        const p = primaryPoints[i]
        position.setXYZ(i, p.x * offset, p.y * offset, p.z * offset)
      }
      position.needsUpdate = true
      manoeuvredLine.computeLineDistances()
      manoeuvredLine.material.opacity = shift * 0.9
      primaryLine.material.opacity = 0.9 - shift * 0.62

      // --- moving bodies ----------------------------------------------
      const t = frame * 0.004
      const primaryAt = primaryPoints[Math.floor((t * 40) % primaryPoints.length)]
      const secondaryAt = secondaryPoints[Math.floor((t * 40) % secondaryPoints.length)]
      primaryDot.position.copy(primaryAt).multiplyScalar(offset)
      secondaryDot.position.copy(secondaryAt)

      // --- conjunction marker -----------------------------------------
      const pulse = burned ? 0.16 : 0.45 + 0.38 * Math.sin(frame * 0.07)
      halo.material.opacity = pulse
      halo.scale.setScalar(burned ? 1 : 1 + 0.16 * Math.sin(frame * 0.07))
      halo.lookAt(camera.position)
      marker.position.copy(conjunctionAt).multiplyScalar(burned ? offset : 1)

      const tone = burned ? RESOLVED : CONJUNCTION
      marker.material.color.lerp(tone, 0.05)
      halo.material.color.lerp(tone, 0.05)
      secondaryLine.material.color.lerp(burned ? SAFE_LINE : CONJUNCTION, 0.04)

      renderer.render(scene, camera)
    }
    render()
    setReady(true)

    const onResize = () => {
      if (!mount.clientWidth) return
      camera.aspect = mount.clientWidth / mount.clientHeight
      camera.updateProjectionMatrix()
      renderer.setSize(mount.clientWidth, mount.clientHeight)
    }
    window.addEventListener('resize', onResize)

    return () => {
      cancelAnimationFrame(raf)
      window.removeEventListener('resize', onResize)
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerup', onUp)
      renderer.domElement.removeEventListener('pointerdown', onDown)
      renderer.domElement.removeEventListener('wheel', onWheel)
      renderer.dispose()
      scene.traverse((object) => {
        if (object.geometry) object.geometry.dispose()
        if (object.material) {
          const materials = Array.isArray(object.material) ? object.material : [object.material]
          materials.forEach((m) => m.dispose())
        }
      })
      if (renderer.domElement.parentNode === mount) mount.removeChild(renderer.domElement)
    }
  }, [])

  return (
    <div className={`relative ${className}`}>
      <div ref={mountRef} className="h-full w-full cursor-grab active:cursor-grabbing" />
      {!ready && (
        <div className="absolute inset-0 flex items-center justify-center">
          <span className="label">initialising orbital view</span>
        </div>
      )}
      <div className="pointer-events-none absolute bottom-3 left-4 flex flex-wrap items-center gap-4">
        <Legend color="#1F7A5A" label="primary" />
        <Legend color={manoeuvred ? '#1F7A5A' : '#C4462F'} label="secondary" />
        {manoeuvred && <Legend color="#1F7A5A" label="manoeuvred track" dashed />}
      </div>
      {timeToTcaDays != null && (
        <div className="pointer-events-none absolute right-4 top-5 text-right">
          <p className="label">time to closest approach</p>
          <p className="font-mono text-2xl leading-none text-ink">
            {timeToTcaDays.toFixed(2)} d
          </p>
        </div>
      )}
      <div className="pointer-events-none absolute bottom-3 right-4">
        <span className="label">drag to rotate · scroll to zoom</span>
      </div>
    </div>
  )
}

function Legend({ color, label, dashed }) {
  return (
    <span className="flex items-center gap-1.5">
      <span
        className={`inline-block h-0.5 w-4 transition-colors duration-700 ${dashed ? 'opacity-70' : ''}`}
        style={{
          background: dashed
            ? `repeating-linear-gradient(90deg, ${color} 0 3px, transparent 3px 6px)`
            : color,
        }}
      />
      <span className="label">{label}</span>
    </span>
  )
}

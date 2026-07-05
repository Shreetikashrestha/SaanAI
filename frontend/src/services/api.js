import axios from 'axios'

const api = axios.create({
  baseURL: '/api',
  timeout: 180_000, // 3 min — SegFormer loads on first request
})

// ── Hairstyle module ────────────────────────────────────────────────────────

export async function detectFacesHairstyle(imageFile) {
  const form = new FormData()
  form.append('image', imageFile)
  const { data } = await api.post('/hairstyle/detect-faces', form)
  return data
}

export async function analyseHairstyle(imageFile, faceIndex = 0) {
  const form = new FormData()
  form.append('image', imageFile)
  form.append('face_index', faceIndex)
  const { data } = await api.post('/hairstyle/analyse', form)
  return data
}

export async function applyHairstyle(imageFile, faceIndex, hairstyleName, hairstyleDesc) {
  const form = new FormData()
  form.append('image', imageFile)
  form.append('face_index', faceIndex)
  form.append('hairstyle_name', hairstyleName)
  form.append('hairstyle_desc', hairstyleDesc)
  const { data } = await api.post('/hairstyle/apply', form)
  return data
}

// ── Hair colour module ──────────────────────────────────────────────────────

export async function detectFacesHairColor(imageFile) {
  const form = new FormData()
  form.append('image', imageFile)
  const { data } = await api.post('/haircolor/detect-faces', form)
  return data
}

export async function analyseHairColor(imageFile, faceIndex = 0) {
  const form = new FormData()
  form.append('image', imageFile)
  form.append('face_index', faceIndex)
  const { data } = await api.post('/haircolor/analyse', form)
  return data
}

export async function applyHairColor(imageFile, faceIndex, colorHex, intensity = 0.85) {
  const form = new FormData()
  form.append('image', imageFile)
  form.append('face_index', faceIndex)
  form.append('color_hex', colorHex)
  form.append('intensity', intensity)
  const { data } = await api.post('/haircolor/apply', form)
  return data
}

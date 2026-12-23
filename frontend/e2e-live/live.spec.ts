import { expect, test } from '@playwright/test'

test('UI talks to the real backend end to end', async ({ page }) => {
  await page.goto('/')
  await expect(page.getByRole('heading', { name: 'New assessment' })).toBeVisible()
  await expect(page.getByText(/Research prototype/)).toBeVisible()
  await expect(page.getByText('Demo data:')).toHaveCount(0)
  await expect(page.getByRole('note').filter({ hasText: 'licensed physician' })).toBeVisible()

  await page.getByLabel('Age').fill('58')
  await page.getByLabel('BMI').fill('31')
  await page.getByLabel('Systolic BP').fill('148')
  await page.getByLabel('Diastolic BP').fill('92')
  await page.getByRole('button', { name: 'Estimate risk' }).click()
  for (const d of ['diabetes', 'hypertension', 'cvd']) await expect(page.getByTestId(`risk-${d}`)).toBeVisible()

  await page.getByRole('button', { name: 'Open full assessment' }).click()
  const drawer = page.getByRole('dialog')
  await drawer.getByRole('tab', { name: 'Clinical note' }).click()
  await drawer.getByRole('button', { name: 'Generate note' }).click()
  await expect(drawer.getByText('Primary Clinical Assessment')).toBeVisible()
  await expect(drawer.getByText(/claims verified/)).toBeVisible()
  await expect(drawer.getByText('Template-written')).toBeVisible() // hermetic run: no Groq key, so the badge must not claim an LLM
  await drawer.getByRole('button', { name: 'Mark reviewed' }).click()
  await page.getByRole('dialog', { name: 'Mark note as reviewed?' }).getByRole('button', { name: 'Mark reviewed' }).click()
  await expect(drawer.getByText(/Reviewed by dev@example.org/)).toBeVisible()
  await page.screenshot({ path: 'test-results/screens/live-note.png' })
  await page.keyboard.press('Escape')

  await page.getByRole('button', { name: 'Assessments' }).click()
  await expect(page.getByText(/Showing 1–1 of 1/)).toBeVisible()

  await page.getByRole('button', { name: 'Model & evidence' }).click()
  await expect(page.getByText('Macro AUROC')).toBeVisible()
  await expect(page.getByText(/Conformal coverage/)).toBeVisible()
})

test('dev-login actually switches identity against the real backend', async ({ page }) => {
  await page.goto('/')
  const nav = page.getByRole('navigation', { name: 'Primary' })
  await nav.getByRole('button', { name: 'Settings' }).click()
  await expect(page.getByText('Dev mode (no real login)')).toBeVisible()
  await expect(page.getByText('dev@example.org')).toBeVisible()

  await page.getByLabel('Name').fill('Dr. Live Test')
  await page.getByRole('combobox', { name: 'Role' }).click()
  await page.getByRole('option', { name: /Admin/ }).click()
  await page.getByRole('button', { name: 'Switch' }).click()
  await expect(page.getByText(/Signed in as Dr\. Live Test \(admin\)/)).toBeVisible()
  await expect(page.locator('header').getByText('Dr. Live Test')).toBeVisible()

  // A cookie-backed session, not a client-side illusion: reloading the page keeps the identity.
  await page.reload()
  await expect(page.locator('header').getByText('Dr. Live Test')).toBeVisible()
  await expect(nav.getByRole('button', { name: 'Audit log' })).toBeVisible()
})

test('real model: recalibrated caution for blank inputs, and the screening estimate only after "no known diagnosis"', async ({ page }) => {
  await page.goto('/')
  await page.getByLabel('Age').fill('58')
  await page.getByLabel('BMI').fill('31')
  await page.getByLabel('Systolic BP').fill('148')
  await page.getByLabel('Diastolic BP').fill('92')
  await page.getByRole('button', { name: 'Estimate risk' }).click()
  await page.getByRole('button', { name: 'Open full assessment' }).click()
  const drawer = page.getByRole('dialog')
  const caution = drawer.getByRole('status').filter({ hasText: 'Incomplete record' })
  await expect(caution).toContainText('recalibrated') // the strict model's sets were adjusted for the blank groups ...
  await expect(caution).toContainText('not independent') // ... and the text says that the check was not independent
  await expect(drawer.getByRole('region', { name: 'Screening estimate: not yet diagnosed' })).toHaveCount(0)
  await page.goto('/') // 'Open full assessment' moved to the Assessments list: start a fresh form
  await page.getByLabel('Age').fill('58')
  await page.getByLabel('BMI').fill('31')
  await page.getByLabel('Systolic BP').fill('148')
  await page.getByLabel('Diastolic BP').fill('92')
  await page.getByRole('radiogroup', { name: 'Already told they have diabetes' }).getByText('No', { exact: true }).click()
  await page.getByRole('button', { name: 'Estimate risk' }).click()
  await page.getByRole('button', { name: 'Open full assessment' }).click()
  const screening = page.getByRole('dialog').getByRole('region', { name: 'Screening estimate: not yet diagnosed' })
  await expect(screening).toContainText('Diabetes')
  await expect(screening).not.toContainText('Hypertension') // only the disease the adult has no known diagnosis of
  await expect(screening).not.toContainText('DEMO VALUES')
  await expect(screening).toContainText('separate model trained only on such adults')
})

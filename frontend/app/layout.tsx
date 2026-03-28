import './globals.css'

export const metadata = {
  title: 'Система мониторинга дорожного полотна',
  description: 'Государственная система оценки приоритета ремонта дорог',
}

export default function RootLayout({
  children,
}: {
  children: React.ReactNode
}) {
  return (
    <html lang="ru">
      <body>{children}</body>
    </html>
  )
}

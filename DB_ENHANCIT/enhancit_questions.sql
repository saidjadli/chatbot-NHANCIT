-- MySQL dump 10.13  Distrib 8.0.43, for Win64 (x86_64)
--
-- Host: localhost    Database: enhancit
-- ------------------------------------------------------
-- Server version	8.0.43

/*!40101 SET @OLD_CHARACTER_SET_CLIENT=@@CHARACTER_SET_CLIENT */;
/*!40101 SET @OLD_CHARACTER_SET_RESULTS=@@CHARACTER_SET_RESULTS */;
/*!40101 SET @OLD_COLLATION_CONNECTION=@@COLLATION_CONNECTION */;
/*!50503 SET NAMES utf8 */;
/*!40103 SET @OLD_TIME_ZONE=@@TIME_ZONE */;
/*!40103 SET TIME_ZONE='+00:00' */;
/*!40014 SET @OLD_UNIQUE_CHECKS=@@UNIQUE_CHECKS, UNIQUE_CHECKS=0 */;
/*!40014 SET @OLD_FOREIGN_KEY_CHECKS=@@FOREIGN_KEY_CHECKS, FOREIGN_KEY_CHECKS=0 */;
/*!40101 SET @OLD_SQL_MODE=@@SQL_MODE, SQL_MODE='NO_AUTO_VALUE_ON_ZERO' */;
/*!40111 SET @OLD_SQL_NOTES=@@SQL_NOTES, SQL_NOTES=0 */;

--
-- Table structure for table `questions`
--

DROP TABLE IF EXISTS `questions`;
/*!40101 SET @saved_cs_client     = @@character_set_client */;
/*!50503 SET character_set_client = utf8mb4 */;
CREATE TABLE `questions` (
  `question_id` varchar(10) NOT NULL,
  `category_id` int DEFAULT NULL,
  `question_text` text NOT NULL,
  PRIMARY KEY (`question_id`),
  KEY `category_id` (`category_id`),
  CONSTRAINT `questions_ibfk_1` FOREIGN KEY (`category_id`) REFERENCES `categories` (`category_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
/*!40101 SET character_set_client = @saved_cs_client */;

--
-- Dumping data for table `questions`
--

LOCK TABLES `questions` WRITE;
/*!40000 ALTER TABLE `questions` DISABLE KEYS */;
INSERT INTO `questions` VALUES ('AD01',4,'I am comfortable adjusting my approach when a project’s goals or requirements change.'),('AD02',4,'How quickly do you adapt to changes in processes or procedures?'),('AD03',4,'I see change as an opportunity for growth rather than a challenge to overcome.'),('AD04',4,'When priorities shift unexpectedly, I stay focused and productive.'),('AD05',4,'I can quickly learn and apply new skills or knowledge as needed.'),('AD06',4,'How comfortable are you working in an unpredictable or fast-changing environment?'),('AD07',4,'I remain positive and calm under pressure or during major changes.'),('AD08',4,'I actively seek out ways to help my team adapt to changes.'),('AD09',4,'I enjoy taking on new challenges, even if they require me to step outside of my comfort zone.'),('AD10',4,'I seek feedback on how I handle change to improve my adaptability in the future.'),('CI01',5,'I consistently look for ways to improve my own performance and efficiency at work.'),('CI02',5,'How often do you identify areas within the organization that could benefit from improvement?'),('CI03',5,'I am willing to invest time in learning new methods, tools, or processes to enhance my work.'),('CI04',5,'When I make a mistake, I focus on learning from it to prevent it from happening again.'),('CI05',5,'I encourage others to share innovative ideas to improve processes or solve problems.'),('CI06',5,'I keep myself updated with the latest developments and trends in my field.'),('CI07',5,'How frequently do you suggest new ways to increase efficiency or productivity in your role?'),('CI08',5,'I seek opportunities to learn from experienced colleagues or industry experts.'),('CI09',5,'I am committed to achieving excellence in all aspects of my work.'),('CI10',5,'How likely are you to adopt new technologies or tools to improve work quality?'),('CO01',2,'How often do you actively seek opportunities to collaborate with colleagues from different departments or teams?'),('CO02',2,'When working on a team project, I contribute my skills and knowledge to achieve collective goals.'),('CO03',2,'I make an effort to understand the perspectives and ideas of my colleagues.'),('CO04',2,'I openly share information and updates with my team to ensure everyone is aligned.'),('CO05',2,'I value and respect input from all team members, even if it differs from my own perspective.'),('CO06',2,'When conflicts arise within the team, I actively work to resolve them constructively.'),('CO07',2,'I encourage collaboration and actively involve others in decision-making processes.'),('CO08',2,'How comfortable are you sharing ideas during team discussions or meetings?'),('CO09',2,'I frequently acknowledge and appreciate the contributions of others.'),('CO10',2,'I make an effort to build strong working relationships with colleagues.'),('OP01',3,'When receiving constructive feedback, I:'),('OP02',3,'How often do you actively seek feedback from your supervisors or colleagues to enhance your performance?'),('OP03',3,'I view feedback as an opportunity for growth and development.'),('OP04',3,'I remain open-minded when receiving suggestions for improvement.'),('OP05',3,'When I disagree with feedback, I address it professionally and respectfully.'),('OP06',3,'I proactively follow up with colleagues or supervisors to clarify feedback when needed.'),('OP07',3,'How comfortable are you providing feedback to others in a constructive manner?'),('OP08',3,'I regularly review past feedback to ensure I have addressed it effectively.'),('OP09',3,'I appreciate receiving recognition for work well done.'),('OP10',3,'I encourage a culture of feedback within my team or department.'),('PR01',1,'When I identify areas for improvement in my work, I: Take immediate action to address them. Discuss them with my supervisor or team for further guidance. Wait for instructions from my supervisor before taking action. Just ignore them and move to something else'),('PR02',1,'How often do you suggest new ideas or improvements to your team or organization?'),('PR03',1,'When a problem arises, I actively take steps to solve it rather than waiting for instructions.'),('PR04',1,'I feel confident in making decisions independently when necessary.'),('PR05',1,'I take ownership of my work and responsibilities without being asked.'),('PR06',1,'I consistently set personal goals to enhance my professional growth.'),('PR07',1,'How likely are you to volunteer for tasks outside of your assigned duties?'),('PR08',1,'How comfortable are you with taking on new responsibilities or tasks outside your usual scope?'),('PR09',1,'I seek resources or assistance to complete challenging tasks instead of postponing them.'),('PR10',1,'I take initiative to find solutions when faced with obstacles in my work.');
/*!40000 ALTER TABLE `questions` ENABLE KEYS */;
UNLOCK TABLES;
/*!40103 SET TIME_ZONE=@OLD_TIME_ZONE */;

/*!40101 SET SQL_MODE=@OLD_SQL_MODE */;
/*!40014 SET FOREIGN_KEY_CHECKS=@OLD_FOREIGN_KEY_CHECKS */;
/*!40014 SET UNIQUE_CHECKS=@OLD_UNIQUE_CHECKS */;
/*!40101 SET CHARACTER_SET_CLIENT=@OLD_CHARACTER_SET_CLIENT */;
/*!40101 SET CHARACTER_SET_RESULTS=@OLD_CHARACTER_SET_RESULTS */;
/*!40101 SET COLLATION_CONNECTION=@OLD_COLLATION_CONNECTION */;
/*!40111 SET SQL_NOTES=@OLD_SQL_NOTES */;

-- Dump completed on 2025-09-14 20:37:55
